// mqb::fiber::UbersMeerFiber::Exchange (mqb/fiber/ubers_meer_fiber.h): the one recorder of the prompt pass's
// exchange between cards, against lists that only write down what they are given. Host only.
//
// A stand-in model with the crossings the real ones have - a partial sum each card adds for its rows, finished rows
// each card computes alone and the others read, a landing slot of the unit's parity, an activation buffer it writes
// again later in the unit, rows read behind a cut, a chunk's last rows kept by every card - is recorded for 1, 2, 4
// and 8 cards, one chunk and several, each chunk's steps in turn and one step behind. The record is then run as the
// cards would run it, every list in order and every wait behind its signal, and checked:
//   1. it ends: no list waits for an event nothing signals;
//   2. no two commands touch the same row of a buffer without an order between them when one of them writes;
//   3. every row a command reads holds what the model says it reads there: a row is not read before it has arrived,
//      and not written again before its last reader.
// The same model recorded without the wait for a card's own copy of its finished rows fails check 2; a walk whose
// work throws at a middle step abandons the lists once.
//
// The models' own crossings are replayed with what their units read and write between them: the rows, the scratch the
// chunks in flight share and the state one chunk leaves for the next. The units and their facts are the models' own
// (model/<name>/chunk_units.h), and the order comes from them: the one XMXCaesar takes, and drawn ones, any order the
// facts allow. So a fact that allows too much is found here.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <map>
#include <string>
#include <vector>

#include "check.h"
#include "model/inkling2/chunk_units.h"
#include "model/inkling2/crossings.h"
#include "model/muse15/chunk_units.h"
#include "model/muse15/crossings.h"
#include "model/qwen38/chunk_units.h"
#include "model/qwen38/tp_ubers_meer.h"
#include "model/qwen4/chunk_units.h"
#include "model/qwen4/exchange.h"
#include "model/qwen4/sizes.h"
#include "mqb/fiber/ubers_meer_fiber.h"
#include "mqb/fiber/ubers_meer_sums.h"
#include "mqb/prefill/order.h"
#include "mqb/prefill/order_rules.h"

namespace {
using S = mqb::fiber::UbersMeerFiber;

// What a row of a buffer holds: a number the stand-in model makes up for every value it writes.
using Value = uint64_t;
constexpr Value kNothing = 0;

constexpr size_t kRowBytes = 8;       // every stand-in buffer: 8 bytes a row
constexpr uint32_t kMaxRows = 1 << 12;
// A row's address: card, lane, buffer and row.
void* address(uint32_t card, uint32_t lane, uint32_t buffer, uint32_t row = 0) {
  return reinterpret_cast<void*>((uint64_t(card + 1) << 40) | (uint64_t(lane) << 32) | (uint64_t(buffer) << 20) |
                                 uint64_t(row) * kRowBytes);
}
constexpr size_t kCell = 4;           // what the replay tells apart: every piece of a real buffer is whole cells
uint64_t cell(const void* at, uint32_t row = 0) {
  return (reinterpret_cast<uint64_t>(at) + uint64_t(row) * kRowBytes) / kCell;
}

struct Access {
  uint64_t cell = 0;
  bool write = false;
  Value value = kNothing;   // a write: what the row holds afterwards; a read: what it must hold
};
struct Op {
  enum class What { Launch, Signal, Wait, Copy } what = What::Launch;
  uint32_t event = 0;
  std::vector<Access> rows;                            // a launch's
  std::vector<std::pair<uint64_t, uint64_t>> copies;   // a copy's (from cell, to cell)
};

// The lists that write down what they are given: a compute list and a copy list a card.
struct Record : S::Lists {
  explicit Record(uint32_t cards) : lists(2 * cards) {}
  std::vector<std::vector<Op>> lists;   // card r: compute 2r, copy 2r + 1
  void signal(uint32_t card, uint32_t event) override { lists[2 * card].push_back({Op::What::Signal, event, {}, {}}); }
  void signal_done(uint32_t card, uint32_t event) override { signal(card, event); }
  void wait_done(uint32_t card, uint32_t event) override { wait(card, event); }
  void wait(uint32_t card, uint32_t event) override { lists[2 * card].push_back({Op::What::Wait, event, {}, {}}); }
  void copy_wait(uint32_t card, uint32_t event) override {
    lists[2 * card + 1].push_back({Op::What::Wait, event, {}, {}});
  }
  void copy(uint32_t from, uint32_t, void* dst, const void* src, size_t row_bytes, size_t dst_pitch, size_t src_pitch,
            uint32_t count) override {
    // a row of the stand-in buffers is kRowBytes wide; a real buffer's row is one cell at its own pitch
    CHECK(row_bytes <= src_pitch && row_bytes <= dst_pitch && src_pitch % kCell == 0 && dst_pitch % kCell == 0);
    Op op{Op::What::Copy, 0, {}, {}};
    for (uint32_t i = 0; i < count; ++i)
      op.copies.push_back({cell(src) + i * (src_pitch / kCell), cell(dst) + i * (dst_pitch / kCell)});
    lists[2 * from + 1].push_back(std::move(op));
  }
  void copy_signal(uint32_t card, uint32_t event) override {
    lists[2 * card + 1].push_back({Op::What::Signal, event, {}, {}});
  }
  void prepare(uint32_t, uint64_t) override {}
  bool release() noexcept override { return true; }
  bool host_wait(uint32_t) const override { return true; }
  bool signalled(uint32_t) const override { return false; }
  void* copy_list(uint32_t) override { return nullptr; }
  void abandon() noexcept override { ++abandoned; }
  uint32_t abandoned = 0;
  void launch(uint32_t card, std::vector<Access> rows) { lists[2 * card].push_back({Op::What::Launch, 0, std::move(rows), {}}); }
};

// The record run as the cards run it. Returns what went wrong, empty when nothing did.
std::string run(const Record& rec) {
  const size_t L = rec.lists.size();
  using Clock = std::vector<uint32_t>;   // a list's view of how far every list has come
  std::vector<Clock> clock(L, Clock(L, 0));
  std::vector<size_t> next(L, 0);
  std::map<uint32_t, Clock> signalled;
  struct Cell {
    Value value = kNothing;
    Clock written;                // the clock of its last write (empty: never written)
    size_t writer = 0;
    std::vector<uint32_t> read;   // by list: the time of its last read since that write
  };
  std::map<uint64_t, Cell> memory;
  const auto before = [](const Clock& a, size_t list, const Clock& b) { return a[list] <= b[list]; };
  const auto join = [](Clock& a, const Clock& b) {
    for (size_t i = 0; i < a.size(); ++i) a[i] = std::max(a[i], b[i]);
  };
  const auto read = [&](size_t list, uint64_t at, std::string* why) -> Value {
    Cell& c = memory[at];
    if (c.read.empty()) c.read.assign(L, 0);
    if (!c.written.empty() && !before(c.written, c.writer, clock[list])) *why = "a row is read while another list writes it";
    c.read[list] = clock[list][list];
    return c.value;
  };
  const auto write = [&](size_t list, uint64_t at, Value v, std::string* why) {
    Cell& c = memory[at];
    if (c.read.empty()) c.read.assign(L, 0);
    if (!c.written.empty() && !before(c.written, c.writer, clock[list])) *why = "a row is written by two lists without an order";
    for (size_t r = 0; r < L; ++r)
      if (r != list && c.read[r] > clock[list][r]) *why = "a row is written while another list still reads it";
    c.value = v;
    c.written = clock[list];
    c.writer = list;
    std::fill(c.read.begin(), c.read.end(), 0);
  };
  for (bool any = true; any;) {
    any = false;
    for (size_t l = 0; l < L; ++l) {
      while (next[l] < rec.lists[l].size()) {
        const Op& op = rec.lists[l][next[l]];
        if (op.what == Op::What::Wait) {
          const auto s = signalled.find(op.event);
          if (s == signalled.end()) break;
          join(clock[l], s->second);
        }
        ++clock[l][l];
        std::string why;
        if (op.what == Op::What::Signal) signalled[op.event] = clock[l];
        for (const Access& a : op.rows) {
          if (a.write) {
            write(l, a.cell, a.value, &why);
          } else if (read(l, a.cell, &why) != a.value && why.empty()) {
            why = "a row does not hold what its reader expects";
          }
        }
        for (const auto& [from, to] : op.copies) write(l, to, read(l, from, &why), &why);
        if (!why.empty()) return why + " (list " + std::to_string(l) + ", command " + std::to_string(next[l]) + ")";
        ++next[l];
        any = true;
      }
    }
  }
  for (size_t l = 0; l < L; ++l)
    if (next[l] < rec.lists[l].size()) return "list " + std::to_string(l) + " waits for an event nothing signals";
  return "";
}

// The stand-in model's buffers, a lane's on a card.
enum Buffer : uint32_t {
  kPart,    // this card's half of the unit's sum, every row
  kLand,    // + (unit % 2) * cards + sender: another card's half of the rows this card adds
  kAct = kLand + 16,   // the unit's finished rows, every row; written again as wider activations later in the unit
  kResid,   // the residual: each card's own rows, every row behind the last unit
  kHalo,    // the rows before this card's first that its first rows read
  kLast,    // the chunk's last rows, kept by every card
};
enum Group : uint32_t { kSum, kFinished, kBehind, kTail, kGroups };

Value value(uint32_t what, uint32_t chunk, uint32_t unit, uint32_t card, uint32_t row) {
  return (uint64_t(what + 1) << 56) | (uint64_t(chunk) << 44) | (uint64_t(unit) << 32) | (uint64_t(card) << 24) | row;
}
enum : uint32_t { kHalf, kNormed, kWide, kResidual, kState };

using Units = mqb::prefill::test::Chunks;
// The steps of chunks of `n` steps each: a chunk's step stands behind more than `behind` further ones of the chunk before.
std::vector<uint32_t> turns(uint32_t chunks, uint32_t lanes, uint32_t n, uint32_t behind) {
  std::vector<uint32_t> at(chunks, 0), out;
  for (bool any = true; any;) {
    any = false;
    for (uint32_t c = 0; c < chunks; ++c) {
      if (at[c] == n || (c >= lanes && at[c - lanes] < n) || (c > 0 && at[c - 1] < n && at[c - 1] <= at[c] + behind)) continue;
      out.push_back(c), ++at[c], any = true;
    }
  }
  return out;
}
// Order `draw` of a walk of a model's units: 0 the rule's, at the cuts these are; from 1 on one the facts allow.
std::vector<uint32_t> steps_of(const Units& units, uint32_t lanes, uint32_t draw) {
  if (draw != 0) return mqb::prefill::test::allowed(units, lanes, draw);
  const std::array<Units, mqb::prefill::kCuts> forms{units, units, units};
  return mqb::prefill::order(forms, lanes).steps;
}
constexpr uint32_t kDraws = 6;

struct Model {
  uint32_t cards, lanes, units, rows;
  bool own_copy_waited = true;   // false: recorded without the wait for the card's own copy of its finished rows
  uint32_t throw_at = UINT32_MAX;   // the work of this step of chunk 1 throws on the last card
  // the chunk's last rows cross as rows their sender keeps: no card waits for its own copy before the chunk's end
  bool tail_kept = false;
  bool kept_written = false;   // and the sender writes them again all the same
  S split(uint32_t chunk) const { return S(cards, {.min_rows = 16, .step = 4, .back = 3}, rows + chunk % 2 * 4); }

  // Records chunk `chunk`'s step for `card`; a unit is the steps glue and body.
  bool work(Record& rec, uint32_t card, uint32_t chunk, uint32_t step, S::Exchange::At& at) const {
    if (chunk == 1 && step == throw_at && card + 1 == cards) throw std::runtime_error("the work stopped");
    const uint32_t unit = step / 2, lane = at.lane();
    const S s = split(chunk);
    const uint32_t n = s.rows();
    const S::Rows own = s.own(card);
    const auto rows = [&](uint32_t buffer, S::Rows r, bool wr, auto&& v) {
      std::vector<Access> out;
      for (uint32_t i = r.first; i < r.end(); ++i) out.push_back({cell(address(card, lane, buffer), i), wr, v(i)});
      return out;
    };
    const auto launch = [&](std::initializer_list<std::vector<Access>> parts) {
      std::vector<Access> all;
      for (const auto& p : parts) all.insert(all.end(), p.begin(), p.end());
      rec.launch(card, std::move(all));
    };
    // the sum's crossing of a unit as this card sends it: each sender's rows land in a slot of its own on the receiver
    const auto sum_from_here = [&](uint32_t u) {
      return S::Crossing{u, kSum, s.plan(S::Kind::Sum), {{kPart, kLand + (u % 2) * cards + card, 0, 0, kRowBytes, 0, 0, 1}},
                         S::Dst::Free};
    };
    const S::Crossing finished{unit, kFinished, s.plan(S::Kind::Finished), {{kAct, kAct, 0, 0, kRowBytes, 0, 0, 1}},
                               S::Dst::Busy};
    const S::Crossing behind{unit, kBehind, s.rows_before(3), {{kAct, kHalo, 0, 0, kRowBytes, 0, 0, 1}}, S::Dst::Busy};
    if (step % 2 == 0) {   // the glue: the sums of the unit before folded over this card's rows, its finished rows
      if (unit > 0) {
        std::vector<std::vector<Access>> reads;
        for (uint32_t from = 0; from < cards; ++from) {
          if (from == card) {
            reads.push_back(rows(kPart, own, false, [&](uint32_t i) { return value(kHalf, chunk, unit - 1, card, i); }));
          } else {
            reads.push_back(rows(kLand + ((unit - 1) % 2) * cards + from, own, false,
                                 [&](uint32_t i) { return value(kHalf, chunk, unit - 1, from, i); }));
          }
        }
        at.arrive(sum_from_here(unit - 1));
        std::vector<Access> flat;
        for (const auto& p : reads) flat.insert(flat.end(), p.begin(), p.end());
        const auto w = rows(kAct, own, true, [&](uint32_t i) { return value(kNormed, chunk, unit, 0, i); });
        const auto res = rows(kResid, own, true, [&](uint32_t i) { return value(kResidual, chunk, unit, 0, i); });
        flat.insert(flat.end(), w.begin(), w.end());
        flat.insert(flat.end(), res.begin(), res.end());
        rec.launch(card, std::move(flat));
      } else {   // unit 0: every card makes every row itself
        launch({rows(kAct, {0, n}, true, [&](uint32_t i) { return value(kNormed, chunk, 0, 0, i); }),
                rows(kResid, {0, n}, true, [&](uint32_t i) { return value(kResidual, chunk, 0, 0, i); })});
      }
      if (unit > 0) {
        at.send(finished);
        at.send(behind);
      }
      return true;
    }
    // the body: reads every card's finished rows, the rows behind its own, writes the activations again, its half
    if (unit > 0) {
      if (own_copy_waited) {
        at.arrive(finished);
      } else {   // the other cards' rows alone
        S::Crossing others = finished;
        std::erase_if(others.rows, [&](const S::Copy& e) { return e.from == card; });
        at.arrive(others);
      }
      at.arrive(behind);
    }
    std::vector<Access> body = rows(kAct, {0, n}, false, [&](uint32_t i) { return value(kNormed, chunk, unit, 0, i); });
    if (unit > 0 && s.split() && card > 0) {
      const uint32_t back = std::min(3u, own.first);
      const auto h = rows(kHalo, {own.first - back, back}, false, [&](uint32_t i) { return value(kNormed, chunk, unit, 0, i); });
      body.insert(body.end(), h.begin(), h.end());
    }
    const auto wide = rows(kAct, {0, n}, true, [&](uint32_t i) { return value(kWide, chunk, unit, card, i); });
    const auto half = rows(kPart, {0, n}, true, [&](uint32_t i) { return value(kHalf, chunk, unit, card, i); });
    body.insert(body.end(), wide.begin(), wide.end());
    body.insert(body.end(), half.begin(), half.end());
    rec.launch(card, std::move(body));
    if (unit + 1 < units) {
      at.send(sum_from_here(unit));
      return true;
    }
    // behind the last unit: the chunk's last rows, which every card keeps
    const S::Crossing tail{unit, kTail, s.rows_to_all({n - 2, 2}), {{kResid, kLast, 0, 0, kRowBytes, 0, 0, 1}},
                           S::Dst::Free, tail_kept ? S::Src::Kept : S::Src::Rewritten};
    at.send(tail);
    at.arrive(tail);
    if (kept_written) launch({rows(kResid, {n - 2, 2}, true, [&](uint32_t i) { return value(kState, chunk, unit, card, i); })});
    return false;
  }
};

std::string record_and_run(const Model& m, uint32_t chunks, uint32_t stagger) {
  Record rec(m.cards);
  const S::Shape shape{m.cards, m.lanes, m.units, kGroups};
  S::Exchange x(shape, rec, [](uint32_t card, uint32_t lane, uint32_t buffer) { return address(card, lane, buffer); });
  uint32_t ended = 0;
  const uint32_t ran = x.walk(
      chunks, turns(chunks, m.lanes, 2 * m.units, stagger),
      [&](uint32_t card, uint32_t chunk, uint32_t step, S::Exchange::At& at) { return m.work(rec, card, chunk, step, at); },
      [&](uint32_t) {
        ++ended;
        return true;
      });
  CHECK_EQ(ran, chunks);
  CHECK_EQ(ended, chunks);
  CHECK(S::Exchange::events(shape, chunks) > 0);
  // one card: its list holds the model's launches alone, no signal and no wait
  if (m.cards == 1)
    for (const auto& list : rec.lists) CHECK(std::ranges::all_of(list, [](const Op& op) { return op.what == Op::What::Launch; }));
  return run(rec);
}

// The state a chunk's unit reads and leaves for the next chunk: K/V rows, recurrent state, rings. `slot`: which of the
// model's.
void state(Record& rec, uint32_t card, uint32_t chunk, uint32_t slot) {
  const uint64_t at = cell(address(card, 200, slot));
  std::vector<Access> out;
  if (chunk > 0) out.push_back({at, false, value(kState, chunk - 1, slot, card, 77)});
  out.push_back({at, true, value(kState, chunk, slot, card, 77)});
  rec.launch(card, std::move(out));
}

// Muse Glimmer 1.5's crossings with what its units read and write between them (model/muse15/prompt.cc):
//   every unit but the first: the sums of the unit before arrive; the post-add reads this card's half and the
//     others' landings over its own rows and writes the output (and the residual) there; the output is sent; the
//     first product reads this card's rows of it, the others' arrive, it reads theirs;
//   every unit but the last: the middle writes wider activations over every row of the output's buffers; the last
//     product writes the rows the other cards add, they are sent, it writes the rest.
// A buffer's row is one cell at the piece's own pitch. A chunk of several prompts taps the residual of two layers.
std::string muse_replay(uint32_t cards, uint32_t chunks, bool act_int8, bool sums_int8, uint32_t n, uint32_t draw) {
  namespace mc = model::muse::cross;
  const mc::Crossings x{512, 3, 4096, act_int8, sums_int8};
  const S::Rule rule{.min_rows = 512, .tile = 256, .tile_rows = 512};
  Record rec(cards);
  const S::Shape shape{cards, 2, x.units(), mc::kGroups};
  // a buffer's base: far enough apart for a lane's rows at any pitch
  const auto base = [](uint32_t card, uint32_t lane, uint32_t buffer) {
    return reinterpret_cast<void*>((uint64_t(card + 1) << 44) | (uint64_t(lane) << 40) | (uint64_t(buffer) << 34));
  };
  S::Exchange ex(shape, rec, base);
  // one piece's row `row` of a buffer, by the adapter's own offsets and pitch
  const auto at_piece = [&](uint32_t card, uint32_t lane, uint32_t buffer, size_t off, size_t pitch, uint32_t row) {
    return cell(static_cast<char*>(base(card, lane, buffer)) + off + size_t(row) * pitch);
  };
  Units units;
  for (uint32_t h = 0; h < chunks; ++h)
    units.push_back(model::muse::unit_facts({.pos = h * n, .rows = n - h % 2 * 256, .hidden = 512, .layers = 3, .q = 256,
                                             .qkvg = 544, .inter = 1024, .window = 2048, .sum_bytes = sums_int8 ? 1u : 2u}));
  CHECK_EQ(units[0].size(), size_t(x.units()));
  ex.walk(
      chunks, steps_of(units, 2, draw),
      [&](uint32_t card, uint32_t chunk, uint32_t u, S::Exchange::At& at) {
        if (u + 1 < x.units()) state(rec, card, chunk, u);
        const uint32_t lane = at.lane();
        const S split(cards, rule, n - chunk % 2 * 256);
        const S::Rows own = split.own(card);
        const std::vector<S::Rows> taps{{3, 5}, {split.rows() - 9, 9}};
        const bool tapped = u == 2 || u == 4;
        const auto acc = [&](std::vector<Access>& out, const S::Piece& p, bool dst, S::Rows r, bool wr, auto&& v) {
          for (uint32_t i = r.first; i < r.end(); ++i)
            out.push_back({at_piece(card, lane, dst ? p.dst : p.src, dst ? p.dst_at : p.src_at,
                                    dst ? p.dst_pitch ? p.dst_pitch : p.row_bytes : p.src_pitch ? p.src_pitch : p.row_bytes,
                                    i),
                           wr, v(i)});
        };
        if (u > 0) {
          const S::Crossing before = x.sums(u - 1, split);
          at.arrive(before);
          std::vector<Access> post;
          for (const S::Piece& p : before.pieces) {
            acc(post, p, false, own, false, [&](uint32_t i) { return value(kHalf, chunk, u - 1, card, i); });
            acc(post, p, true, own, false, [&](uint32_t i) { return value(kHalf, chunk, u - 1, 1 - card, i); });
          }
          const S::Crossing out = x.finished(u, split);
          for (const S::Piece& p : out.pieces)
            acc(post, p, false, own, true, [&](uint32_t i) { return value(kNormed, chunk, u, 0, i); });
          const S::Crossing res = x.taps(u, split, taps);
          acc(post, res.pieces[0], false, own, true, [&](uint32_t i) { return value(kResidual, chunk, u, 0, i); });
          rec.launch(card, std::move(post));
          at.send(out);
          if (tapped) at.send(res);
          std::vector<Access> mine, all;
          for (const S::Piece& p : out.pieces)
            acc(mine, p, false, own, false, [&](uint32_t i) { return value(kNormed, chunk, u, 0, i); });
          rec.launch(card, std::move(mine));
          at.arrive(out);
          if (tapped) at.arrive(res);
          for (const S::Piece& p : out.pieces)
            acc(all, p, false, {0, split.rows()}, false, [&](uint32_t i) { return value(kNormed, chunk, u, 0, i); });
          if (tapped)
            for (const S::Rows t : taps)
              acc(all, res.pieces[0], false, t, false, [&](uint32_t i) { return value(kResidual, chunk, u, 0, i); });
          rec.launch(card, std::move(all));
        } else {   // the embedding: every card writes every row of the residual
          std::vector<Access> emb;
          acc(emb, x.taps(0, split, taps).pieces[0], false, {0, split.rows()}, true,
              [&](uint32_t i) { return value(kResidual, chunk, 0, 0, i); });
          rec.launch(card, std::move(emb));
        }
        if (u + 1 == x.units()) return false;
        // the middle: wider activations over every row of each form of the output
        std::vector<Access> middle;
        for (const bool i8 : {false, true})
          for (const S::Piece& p : mc::Crossings{512, 3, 4096, i8, sums_int8}.finished(1, split).pieces)
            acc(middle, p, false, {0, split.rows()}, true, [&](uint32_t i) { return value(kWide, chunk, u, card, i); });
        rec.launch(card, std::move(middle));
        const S::Crossing sum = x.sums(u, split);
        std::vector<Access> there, here;
        for (const S::Copy& e : sum.rows)
          if (e.from == card)
            for (const S::Piece& p : sum.pieces)
              acc(there, p, false, e.rows, true, [&](uint32_t i) { return value(kHalf, chunk, u, card, i); });
        rec.launch(card, std::move(there));
        at.send(sum);
        if (split.split())
          for (const S::Piece& p : sum.pieces)
            acc(here, p, false, own, true, [&](uint32_t i) { return value(kHalf, chunk, u, card, i); });
        rec.launch(card, std::move(here));
        return true;
      },
      [](uint32_t) { return true; });
  return run(rec);
}
// The scales of Muse's packed rows cross from where the pack writes them and land where the sum reads them, whatever the
// chunk's rows.
void muse_scales() {
  constexpr uint32_t kRows = 4096, kWidth = 512;
  const mqb::fiber::UbersMeerSums sums({.cards = 2, .width = kWidth, .rows = kRows, .form = S::Form::Int8});
  const model::muse::cross::Crossings x{kWidth, 3, kRows, true, true};
  for (const uint32_t n : {17u, 640u, 2048u, kRows})
    for (const uint32_t u : {0u, 1u}) {
      const std::vector<S::Piece> pieces = x.sums(u, S(2, {.min_rows = 512, .tile = 256, .tile_rows = 512}, n)).pieces;
      CHECK_EQ(pieces.size(), size_t(2));
      CHECK_EQ(pieces[1].src_at - pieces[0].src_at, sums.scales_at());
      CHECK_EQ(pieces[1].dst_at - pieces[0].dst_at, sums.scales_at());
    }
}
// What the models' replays share: a buffer's base far enough apart for a lane's rows at any pitch, and a piece's
// rows on the card that sends them (src) or where a sender's rows landed (dst).
void* far_base(uint32_t card, uint32_t lane, uint32_t buffer) {
  return reinterpret_cast<void*>((uint64_t(card + 1) << 44) | (uint64_t(lane) << 40) | (uint64_t(buffer) << 34));
}
struct Rows {
  uint32_t card, lane;
  uint64_t at(uint32_t buffer, size_t off, size_t pitch, uint32_t row) const {
    return cell(static_cast<char*>(far_base(card, lane, buffer)) + off + size_t(row) * pitch);
  }
  template <class V>
  void src(std::vector<Access>& out, const S::Piece& p, S::Rows r, bool wr, V&& v) const {
    for (uint32_t i = r.first; i < r.end(); ++i)
      out.push_back({at(p.src, p.src_at, p.src_pitch ? p.src_pitch : p.row_bytes, i), wr, v(i)});
  }
  template <class V>
  void landed(std::vector<Access>& out, const S::Piece& p, uint32_t from, S::Rows r, V&& v) const {
    const size_t slot = size_t(from < card ? from : from - 1) * p.dst_by_sender;
    for (uint32_t i = r.first; i < r.end(); ++i)
      out.push_back({at(p.dst, p.dst_at + slot, p.dst_pitch ? p.dst_pitch : p.row_bytes, i), false, v(i)});
  }
};

// Qwen3.8-27B's crossings with what its units read and write between them (model/qwen38/prompt.cc): a whole chunk's -
// the halves of the unit before arrive, the fold and norm and the products run over every row, the halves are sent; a
// split one's - the fold and norm of the card's rows, whose normed and tapped residual rows are sent; the products that
// read every normed row into the card's scratch; the rest, which reads the scratch and the state and writes the half.
// The scratch is the card's, shared by its chunks. `steps`: another order than the facts'.
std::string qwen38_replay(uint32_t cards, uint32_t chunks, uint32_t n, bool bf16, bool int8, bool head, uint32_t draw,
                          std::vector<uint32_t> steps = {}) {
  using Part = model::q38::ChunkUnit::Part;
  namespace tc = model::q38::tp_cross;
  const uint32_t units = 6;
  const tc::Crossings x{512, 512, units, false};
  const S::Rule rule{.min_rows = 65, .tile = 16, .tile_rows = 65};
  Record rec(cards);
  const S::Shape shape{cards, 2, units, tc::kGroups};
  const uint32_t kScratch = 40;
  S::Exchange ex(shape, rec, far_base);
  const auto rows_of = [&](uint32_t chunk) { return n - chunk % 2 * 16; };
  Units facts;
  for (uint32_t h = 0; h < chunks; ++h) {
    const S split(cards, rule, rows_of(h));
    std::vector<model::q38::HalfSize> sizes(units, {512, 512, 512, 512});
    for (uint32_t u = 0; u < units; u += 2) sizes[u].delta = true;
    facts.push_back(model::q38::unit_facts(sizes, {.pos = h * n, .rows = rows_of(h),
                                                   .own = split.split() ? split.own(0).count : rows_of(h), .hidden = 512}));
  }
  if (steps.empty()) steps = steps_of(facts, 2, draw);
  ex.walk(
      chunks, steps,
      [&](uint32_t card, uint32_t chunk, uint32_t step, S::Exchange::At& at) {
        const bool parts = cards > 1 && S(cards, rule, rows_of(chunk)).split();
        const std::vector<model::q38::ChunkUnit> all = model::q38::chunk_units(units, parts);
        const uint32_t u = all[step].half, C = rows_of(chunk);
        const Part part = all[step].part;
        const Rows m{card, at.lane()};
        const S split = parts ? S(cards, rule, C) : S::whole(cards, C);
        const S::Rows own = split.own(card), every{0, C};
        const bool last = u + 1 == units, head_row = last && head;
        const auto scratch = [&](std::vector<Access>& out, bool wr) {
          out.push_back({Rows{card, 0}.at(kScratch, 0, kRowBytes, 0), wr, value(kWide, chunk, u, card, 0)});
        };
        const auto half = [&](uint32_t unit, uint32_t of) {
          return [=](uint32_t i) { return value(kHalf, chunk, unit, of, i); };
        };
        const auto normed_v = [&](uint32_t i) { return value(kNormed, chunk, u, 0, i); };
        const auto resid_v = [&](uint32_t i) { return value(kResidual, chunk, u, 0, i); };
        const std::vector<S::Rows> taps = u % 2 == 0 ? std::vector<S::Rows>{{7, C - 7}} : std::vector<S::Rows>{};
        std::vector<S::Copy> crossing_resid;
        if (parts && u > 0) {
          for (const S::Rows& t : taps)
            for (const S::Copy& c : split.rows_to_all(t)) crossing_resid.push_back(c);
          if (head_row) crossing_resid = split.rows_to_all({C - 1, 1});
        }
        const S::Crossing normed = x.normed(u, split, bf16, int8), residual = x.residual(u, crossing_resid);
        const S::Piece resid = x.residual(u, {}).pieces[0];
        // the fold of unit u - 1's halves over `r`: this card's and every other card's
        const auto fold = [&](std::vector<Access>& out, S::Rows r) {
          const S::Crossing before = x.halves(u - 1, split);
          for (const S::Piece& p : before.pieces) {
            m.src(out, p, r, false, half(u - 1, card));
            for (uint32_t from = 0; from < cards; ++from)
              if (from != card) m.landed(out, p, from, r, half(u - 1, from));
          }
          m.src(out, resid, r, true, resid_v);
        };
        const auto tapped = [&](std::vector<Access>& out) {
          for (const S::Rows& t : taps) m.src(out, resid, t, false, resid_v);
        };
        const auto send_half = [&] {
          if (last && !head) return;
          std::vector<Access> out;
          for (const S::Piece& p : x.halves(u, split).pieces) m.src(out, p, every, true, half(u, card));
          scratch(out, false);
          rec.launch(card, std::move(out));
          at.send(x.halves(u, split, head_row));
        };
        if (!parts) {
          std::vector<Access> out;
          if (u > 0) {
            at.arrive(x.halves(u - 1, split));
            fold(out, every);
          } else {
            m.src(out, resid, every, true, resid_v);
          }
          tapped(out);
          scratch(out, true);
          rec.launch(card, std::move(out));
          state(rec, card, chunk, u);
          send_half();
        } else if (part == Part::Fold) {
          at.arrive(x.halves(u - 1, split));
          std::vector<Access> out;
          fold(out, own);
          for (const S::Piece& p : normed.pieces) m.src(out, p, own, true, normed_v);
          rec.launch(card, std::move(out));
          at.send(normed);
          at.send(residual);
          return true;
        } else if (part == Part::First) {
          std::vector<Access> out;
          if (u > 0) {
            at.arrive(normed);
            at.arrive(residual);
            for (const S::Piece& p : normed.pieces) m.src(out, p, every, false, normed_v);
          } else {
            m.src(out, resid, every, true, resid_v);
          }
          tapped(out);
          scratch(out, true);
          rec.launch(card, std::move(out));
          return true;
        } else {
          state(rec, card, chunk, u);
          send_half();
        }
        if (!last) return true;
        if (head) {   // the head: the last row's halves and its residual row
          const S::Crossing rows = x.halves(u, split, true);
          at.arrive(rows);
          std::vector<Access> out;
          for (const S::Piece& p : rows.pieces) {
            m.src(out, p, {C - 1, 1}, false, half(u, card));
            for (uint32_t from = 0; from < cards; ++from)
              if (from != card) m.landed(out, p, from, {C - 1, 1}, half(u, from));
          }
          m.src(out, resid, {C - 1, 1}, false, resid_v);
          rec.launch(card, std::move(out));
        }
        return false;
      },
      [](uint32_t) { return true; });
  return run(rec);
}
uint32_t qwen38_walks() {
  uint32_t walks = 0;
  for (const uint32_t cards : {1u, 2u, 4u, 8u})
    for (const uint32_t chunks : {1u, 2u, 3u, 5u})
      for (const auto& [bf16, int8] : {std::pair{true, false}, std::pair{false, true}, std::pair{true, true}})
        for (const bool head : {false, true})
          for (const uint32_t n : {64u, 72u, 256u, 512u}) {   // 64 rows: a whole chunk; 72: a split one and a whole one
            std::string why;
            for (uint32_t draw = 0; draw < kDraws && why.empty(); ++draw)
              why = qwen38_replay(cards, chunks, n, bf16, int8, head, draw);
            if (!why.empty()) {
              std::fprintf(stderr, "Qwen3.8, %u cards, %u chunks, normed bf16 %d int8 %d, head %d, %u rows: %s\n", cards,
                           chunks, bf16, int8, head, n, why.c_str());
              std::exit(1);
            }
            ++walks;
          }
  // a unit in three steps recorded with the chunks' steps in turn: the other chunk's products write the scratch
  // between a chunk's second and third step
  CHECK(!qwen38_replay(2, 2, 512, true, false, false, 0, turns(2, 2, 17, 0)).empty());
  return walks;
}

// Inkling 2 Mini's crossings with what its walk reads and writes between them (model/inkling2/prompt.cc):
// a whole chunk stops at all-reduces alone - the part is written, sent, and the next part adds the landing over
// every row; a chunk whose glue rows the cards split takes an all-reduce and a gather in turn - the card adds the
// landing over its own rows and writes the glue's output there, which is gathered (the streams only k and v read
// behind the first), and the next products read every row. A split chunk's sent rows are kept: `written_early`
// writes the part again before the other card vouched for the copy. `cut`: an attention and its experts in two units each.
std::string inkling_replay(uint32_t cards, uint32_t chunks, uint32_t n, bool int8, bool cut, uint32_t draw,
                           bool written_early = false) {
  namespace ic = model::inkling2::cross;
  const mqb::fiber::UbersMeerSums sums({.cards = cards, .width = model::Inkling2Desc::hidden, .rows = 512,
                                     .form = int8 ? S::Form::Int8 : S::Form::Bf16});
  const S::Rule rule{.min_rows = 65, .tile = 16, .tile_rows = 65};
  // three visits: what a chunk's units end in, by its facts - the first visit's attention has no work in front of it
  const std::vector<model::Inkling2Visit> visits(3, {0, 0, 1024, 0, 0, false, false});
  const uint32_t points = 4 * uint32_t(visits.size()) + 1;
  Record rec(cards);
  S::Exchange ex({cards, 2, points, ic::kGroups}, rec, far_base);
  Units facts;
  std::vector<std::vector<uint32_t>> point_of;   // by chunk and unit: the crossings behind it
  for (uint32_t h = 0; h < chunks; ++h) {
    const uint32_t C = n - h % 2 * 16;
    const S split(cards, rule, C);
    facts.push_back(model::inkling2::unit_facts(visits, {.pos = h * n, .rows = C, .own = split.split() ? split.own(0).count : C,
                                                         .split = split.split(), .cut = cut, .q = 256, .kv = 64, .inter = 64,
                                                         .sum_bytes = int8 ? 1u : 2u, .route_bytes = 64, .heads = h + 1 == chunks}));
    std::vector<uint32_t>& crossed = point_of.emplace_back();
    uint32_t c = 0;
    for (const mqb::prefill::Unit& unit : facts.back()) crossed.push_back(c), c += unit.sends != 0;
  }
  const std::array<ic::Range, 2> first{{{ic::kInputs, 0, 16}, {ic::kRoutes, 64, 4}}};
  const std::array<ic::Range, 1> late{{{ic::kProjections, 0, 8}}};
  ex.walk(
      chunks, steps_of(facts, 2, draw),
      [&](uint32_t card, uint32_t chunk, uint32_t step, S::Exchange::At& at) {
        const uint32_t C = n - chunk % 2 * 16, c = point_of[chunk][step], count = uint32_t(facts[chunk].size());
        const mqb::prefill::Unit& unit = facts[chunk][step];
        const Rows m{card, at.lane()};
        const S split(cards, rule, C);
        // the visits' histories and caches: the attention and the work in front of the experts read the ones the chunk
        // before left at their visit; a visit's end writes them, in front of the next attention's own work
        const bool rows_split = split.split();
        const uint32_t at_visit = rows_split ? c / 4 : c / 2, none = 99;
        const uint32_t ends = rows_split ? (c % 4 == 3 ? c / 4 : none) : (c % 2 == 0 && c > 0 ? c / 2 - 1 : none);
        std::vector<Access> visit;
        const auto past = [&](uint32_t v) {
          if (chunk > 0) visit.push_back({cell(address(card, 200, v)), false, value(kState, chunk - 1, v, card, 77)});
        };
        if (ends != none && (step == 0 || facts[chunk][step - 1].sends != 0)) {
          past(ends);
          visit.push_back({cell(address(card, 200, ends)), true, value(kState, chunk, ends, card, 77)});
        }
        if (at_visit < visits.size() && (!rows_split || c % 4 < 3)) past(at_visit);
        rec.launch(card, std::move(visit));
        const bool behind_cut = step > 0 && facts[chunk][step - 1].sends == 0, cuts = unit.sends == 0 && step + 1 < count;
        const S::Rows own = split.own(card), every{0, C};
        const std::array<S::Rows, 1> prompt{every};   // one request's rows
        const bool gathers = split.split();
        const auto part = [&](uint32_t point, uint32_t of) {
          return [=](uint32_t i) { return value(kHalf, chunk, point, of, i); };
        };
        const auto glue = [&](uint32_t i) { return value(kNormed, chunk, c, 0, i); };
        std::vector<Access> out;
        // an all-reduce at even points (every point of a whole chunk), a gather at odd ones
        const bool reduce = !gathers || c % 2 == 0;
        const uint32_t before = gathers ? c - 1 : c - 1;
        if (behind_cut) {   // its rows arrived in the unit before
        } else if (c > 0 && (reduce ? gathers : true)) {
          if (reduce) {   // behind a gather: every row of the glue's output, then the late streams
            const S::Crossing g = ic::gather(before, ic::kGather, split, first);
            const S::Crossing gl = ic::gather(before, ic::kGatherLate, split, late);
            at.arrive(g);
            for (const S::Piece& p : g.pieces) m.src(out, p, every, false, [&](uint32_t i) { return value(kNormed, chunk, before, 0, i); });
            rec.launch(card, std::move(out));
            out.clear();
            at.arrive(gl);
            for (const S::Piece& p : gl.pieces) m.src(out, p, every, false, [&](uint32_t i) { return value(kNormed, chunk, before, 0, i); });
          } else {   // behind an all-reduce: the parts added over the rows this card reads
            const S::Crossing sum = ic::sum(before, split, prompt, sums);
            at.arrive(sum);
            const S::Rows r = gathers ? own : every;
            for (const S::Piece& p : sum.pieces) {
              m.src(out, p, r, false, part(before, card));
              for (uint32_t from = 0; from < cards; ++from)
                if (from != card) m.landed(out, p, from, r, part(before, from));
            }
          }
        } else if (c > 0) {   // a whole chunk: the all-reduce before
          const S::Crossing sum = ic::sum(c - 1, split, prompt, sums);
          at.arrive(sum);
          for (const S::Piece& p : sum.pieces) {
            m.src(out, p, every, false, part(c - 1, card));
            for (uint32_t from = 0; from < cards; ++from)
              if (from != card) m.landed(out, p, from, every, part(c - 1, from));
          }
        }
        if (cuts || step + 1 == count) {
          rec.launch(card, std::move(out));
          return cuts;
        }
        if (reduce) {   // this point's part, every row
          const S::Crossing sum = ic::sum(c, split, prompt, sums);
          for (const S::Piece& p : sum.pieces) m.src(out, p, every, true, part(c, card));
          rec.launch(card, std::move(out));
          at.send(sum);
          if (written_early && gathers) {
            std::vector<Access> again;
            for (const S::Piece& p : sum.pieces) m.src(again, p, every, true, part(c, card));
            rec.launch(card, std::move(again));
          }
        } else {   // the glue's output over this card's rows
          const S::Crossing g = ic::gather(c, ic::kGather, split, first);
          const S::Crossing gl = ic::gather(c, ic::kGatherLate, split, late);
          for (const S::Piece& p : g.pieces) m.src(out, p, own, true, glue);
          for (const S::Piece& p : gl.pieces) m.src(out, p, own, true, glue);
          rec.launch(card, std::move(out));
          at.send(g);
          at.send(gl);
        }
        return true;
      },
      [](uint32_t) { return true; });
  return run(rec);
}
uint32_t inkling_walks() {
  uint32_t walks = 0;
  for (const uint32_t cards : {1u, 2u})   // a landing holds one other card's part
    for (const uint32_t chunks : {1u, 2u, 3u, 5u})
      for (const bool int8 : {false, true})
        for (const uint32_t n : {64u, 72u, 256u, 512u}) {   // 72 rows: a split chunk and a whole one
          std::string why;
          for (const bool cut : {false, true})
            for (uint32_t draw = 0; draw < kDraws && why.empty(); ++draw) why = inkling_replay(cards, chunks, n, int8, cut, draw);
          if (!why.empty()) {
            std::fprintf(stderr, "Inkling, %u cards, %u chunks, int8 sums %d, %u rows: %s\n", cards, chunks, int8, n, why.c_str());
            std::exit(1);
          }
          ++walks;
        }
  const std::string early = inkling_replay(2, 3, 512, false, false, 0, true);
  CHECK(early.find("still reads it") != std::string::npos || early.find("while another list writes it") != std::string::npos);
  return walks;
}

// The Qwen4 engine's crossings with what its units read and write between them (model/qwen4/prompt.cc), the units those of
// chunk_units(). A chunk whose rows are split: the gated residual adds the fold slot's slices over the card's rows and
// writes its residual, x and route rows there - x and the route rows cross, at the n-gram layer the residual rows before
// the next card's first and the ring from the last card - and the block reads every row and writes the card's slice of the
// unit's fold slot, which crosses. A whole chunk's unit has both, or the residual apart where it is cut. A block in two
// parts leaves rows in the scratch, a mixer's and the experts' apart; an int3 layer's sends the rotation's words between
// them. The slices and the x rows are kept by their sender. The layer's route rows are one buffer of the card for every
// chunk, and so is the experts' buffer that a layer read ahead takes from the layer two before: `ahead`.
struct Qwen4Walk {
  uint32_t cards = 2, chunks = 2, rows = 512;
  bool int3 = false, ahead = false, pf_int8 = false;
  mqb::prefill::Cuts cuts = mqb::prefill::Cuts::None;
};
constexpr uint32_t kQwen4Layers = 6;
model::Qwen4ExpDesc qwen4_desc(const Qwen4Walk& w) {
  model::Qwen4ExpDesc d = model::qwen4exp();   // its n-gram block in layer 1, its sparse attention in layer 3
  d.layers = kQwen4Layers;
  d.forms.routed_bits.assign(d.layers, w.int3 ? 3 : 4);
  d.pf_int8 = w.pf_int8;
  return d;
}
S qwen4_split(const Qwen4Walk& w, uint32_t chunk) {
  return S(w.cards, {.min_rows = 65, .tile = 16, .tile_rows = 65}, w.rows - chunk % 2 * 16);
}
model::qwen4::ChunkShape qwen4_shape(const Qwen4Walk& w, uint32_t chunk) {
  const S split = qwen4_split(w, chunk);
  return {.pos = chunk * w.rows, .rows = split.rows(), .split = split.split(), .cuts = w.cuts, .scratch = model::qwen4::kPfC,
          .ahead = w.ahead};
}
Units qwen4_facts(const Qwen4Walk& w) {
  const model::Qwen4ExpDesc d = qwen4_desc(w);
  Units facts;
  for (uint32_t h = 0; h < w.chunks; ++h) facts.push_back(model::qwen4::unit_facts(d, qwen4_shape(w, h)));
  return facts;
}
std::string qwen4_replay(const Qwen4Walk& w, const std::vector<uint32_t>& steps) {
  namespace qc = model::qwen4::cross;
  using Part = model::qwen4::ChunkUnit::Part;
  const model::Qwen4ExpDesc d = qwen4_desc(w);
  const uint32_t cards = w.cards, units = 2 * d.layers, kMixerRows = 40, kExpertRows = 41;
  const size_t row = 8, slice = size_t(512) * row;
  Record rec(cards);
  // the layers' route rows are the card's, whatever the lane
  const auto base = [](uint32_t card, uint32_t lane, uint32_t buffer) {
    return far_base(card, buffer == qc::kLayerRoutes ? 0 : lane, buffer);
  };
  S::Exchange ex({cards, 4, units, qc::kGroups}, rec, base);
  std::vector<uint32_t> through(units, 0);   // the chunks that have let go of a layer's experts
  std::string why;
  ex.walk(
      w.chunks, steps,
      [&](uint32_t card, uint32_t chunk, uint32_t step, S::Exchange::At& at) {
        const std::vector<model::qwen4::ChunkUnit> all = model::qwen4::chunk_units(d, qwen4_shape(w, chunk));
        const uint32_t u = all[step].block;
        const Part now = all[step].part;
        const Rows m{card, at.lane()};
        const S split = qwen4_split(w, chunk);
        const S::Rows own = split.own(card), every{0, split.rows()};
        const bool moe = u % 2 == 1, turned = w.int3 && moe, last = u + 1 == units, first = now == Part::First;
        const bool whole = now == Part::Whole || now == Part::Block;
        const auto v = [&](uint32_t what, uint32_t unit, uint32_t of) {
          return [=](uint32_t i) { return value(what, chunk, unit, of, i); };
        };
        // one buffer's rows as the recording card sends them, and the same rows of any card where they lie
        const auto rows_block = [&](uint32_t src, uint32_t dst, S::Rows r, size_t src_base = 0, size_t dst_base = 0) {
          return qc::Block{src, dst, src_base + r.first * row, dst_base + r.first * row, row, row, row, r.count};
        };
        const auto cells = [&](std::vector<Access>& out, uint32_t buffer, size_t from, S::Rows r, bool wr, auto&& val) {
          const Rows lane{card, buffer == qc::kLayerRoutes ? 0 : m.lane};
          for (uint32_t i = r.first; i < r.end(); ++i) out.push_back({lane.at(buffer, from, row, i), wr, val(i)});
        };
        const size_t routes = size_t(u / 2) * slice;   // the layer's place in the route rows
        // the convolution rings, from the card of the chunk's last row to every other
        const auto rings = [&](uint32_t unit) {
          std::vector<S::Copy> who;
          for (uint32_t to = 0; to + 1 < cards; ++to) who.push_back({cards - 1, to, {0, 4}, S::Kind::Finished});
          return qc::owned(qc::kConvRing, unit, qc::kConvLanding, 0, row, std::move(who), false);
        };
        // the scratch the chunks share
        const auto scratch = [&](std::vector<Access>& out, uint32_t of, bool wr) {
          out.push_back({Rows{card, 0}.at(of, 0, row, 0), wr, value(kWide, chunk, u, card, of)});
        };
        const auto fold = [](uint32_t unit) { return unit % 2 ? qc::kFold1 : qc::kFold0; };
        // unit `unit`'s slices: each card's at its own place of the fold slot, on every card
        const auto sums = [&](uint32_t unit) {
          const qc::Block b = rows_block(fold(unit), fold(unit), every, card * slice, card * slice);
          return qc::crossing(qc::kSums, unit, cards, {&b, 1});
        };
        const bool ngram = u == 2 * d.ple_layer;
        const uint32_t halo = 11, kRings = 60;   // the n-gram layer's rings, behind the units' states
        // the slices of the unit before added, the residual and x written over the rows this card computes
        const auto residual = [&](std::vector<Access>& out, S::Rows r) {
          if (u > 0) {
            at.arrive(sums(u - 1));
            for (uint32_t from = 0; from < cards; ++from) cells(out, fold(u - 1), from * slice, r, false, v(kHalf, u - 1, from));
          }
          cells(out, qc::kResidual, 0, u > 0 ? r : every, true, v(kResidual, u, 0));
          cells(out, qc::kXRows, 0, r, true, v(kNormed, u, 0));
          if (ngram) {   // its rows go through the mixers' scratch, over the rings the chunk before left
            scratch(out, kMixerRows, true);
            if (chunk > 0) out.push_back({cell(address(card, 200, kRings)), false, value(kState, chunk - 1, kRings, card, 77)});
          }
        };
        if (now == Part::Residual && !split.split()) {
          std::vector<Access> out;
          residual(out, every);
          rec.launch(card, std::move(out));
          return true;
        }
        if (now == Part::Residual) {
          std::vector<Access> out;
          residual(out, own);
          if (moe) cells(out, qc::kLayerRoutes, routes, own, true, v(kState, u, 0));
          if (ngram && card + 1 == cards) cells(out, qc::kConvLanding, 0, {0, 4}, true, v(kState, u, 1));
          rec.launch(card, std::move(out));
          const qc::Block x = rows_block(qc::kXRows, qc::kXRows, own);
          at.send(qc::crossing(qc::kOwnRows, u, cards, {&x, 1}));
          if (moe) {
            const qc::Block r = rows_block(qc::kLayerRoutes, qc::kRouteLanding, own, routes);
            at.send(qc::crossing(qc::kRouteRows, u, cards, {&r, 1}));
          }
          if (ngram) {
            const qc::Block h = rows_block(qc::kResidual, qc::kResidual, {own.end() - halo, halo});
            at.send(qc::crossing(qc::kHalo, u, cards, {&h, 1}));
            at.send(rings(u));
          }
          return true;
        }
        std::vector<Access> out;
        if (first || whole) {
          if (split.split()) {
            at.arrive(qc::crossing(qc::kOwnRows, u, cards, {}));
            if (moe) at.arrive(qc::crossing(qc::kRouteRows, u, cards, {}));
            if (ngram) {
              at.arrive(qc::crossing(qc::kHalo, u, cards, {}));
              at.arrive(rings(u));
              if (card > 0) cells(out, qc::kResidual, 0, {own.first - halo, halo}, false, v(kResidual, u, 0));
              if (card + 1 < cards) cells(out, qc::kConvLanding, 0, {0, 4}, false, v(kState, u, 1));
            }
          } else if (now == Part::Whole) {
            residual(out, every);
          }
          cells(out, qc::kXRows, 0, every, false, v(kNormed, u, 0));
          if (ngram) out.push_back({cell(address(card, 200, kRings)), true, value(kState, chunk, kRings, card, 77)});
          if (moe && split.split()) {   // this card's route rows, the others' from the landing beside them
            cells(out, qc::kLayerRoutes, routes, own, false, v(kState, u, 0));
            for (uint32_t from = 0; from < cards; ++from)
              if (from != card) cells(out, qc::kRouteLanding, 0, split.own(from), false, v(kState, u, 0));
          }
          if (moe) cells(out, qc::kLayerRoutes, routes, every, true, v(kState, u, 0));
          if (!moe || w.int3 || w.pf_int8) scratch(out, kMixerRows, true);
          if (moe) scratch(out, kExpertRows, true);
          if (moe && w.ahead && u >= 4 && through[u - 4] < w.chunks)
            why = "a layer's experts are asked for while a chunk still reads the layer two before";
        }
        if (first) {
          rec.launch(card, std::move(out));
          if (turned) {
            std::vector<Access> words;
            cells(words, qc::kRotStaging, 0, {0, 4}, true, v(kWide, u, card));
            rec.launch(card, std::move(words));
            // each sender's words at a place of their own in the receiver's box
            const qc::Block b{qc::kRotStaging, qc::kRotBox, 0, card * row * 4, row, row, row, 4};
            at.send(qc::crossing(qc::kRotation, u, cards, {&b, 1}));
          }
          return true;
        }
        if (now == Part::Rest) {   // what the first part left, and the words from across the cut
          if (turned) {
            at.arrive(qc::crossing(qc::kRotation, u, cards, {}));
            for (uint32_t from = 0; from < cards; ++from)
              if (from != card) cells(out, qc::kRotBox, from * row * 4, {0, 4}, false, v(kWide, u, from));
          }
          scratch(out, moe ? kExpertRows : kMixerRows, false);
        }
        if (moe && card == 0) ++through[u];
        cells(out, fold(u), card * slice, every, true, v(kHalf, u, card));
        rec.launch(card, std::move(out));
        if (!moe) state(rec, card, chunk, u);
        if (!last) at.send(sums(u));
        return !last;
      },
      [](uint32_t) { return true; });
  return why.empty() ? run(rec) : why;
}
uint32_t qwen4_walks() {
  using mqb::prefill::Cuts;
  uint32_t walks = 0;
  for (const uint32_t cards : {1u, 2u, 4u})
    for (const uint32_t chunks : {1u, 2u, 3u, 4u})
      for (const bool int3 : {false, true})
        for (const bool pf_int8 : {false, true})
          for (const Cuts cuts : {Cuts::None, Cuts::Crossings, Cuts::All})
            for (const uint32_t n : {64u, 72u, 512u}) {   // 64 rows: whole chunks; 72: split ones and whole ones
              const Qwen4Walk w{cards, chunks, n, int3, true, pf_int8, cuts};
              const Units facts = qwen4_facts(w);
              for (uint32_t draw = 0; draw < kDraws; ++draw) {
                const std::string why = qwen4_replay(w, steps_of(facts, 4, draw));
                if (!why.empty()) {
                  std::fprintf(stderr, "Qwen4 engine, %u cards, %u chunks, int3 %d, int8 pass %d, cuts %u, %u rows, order %u: %s\n",
                               cards, chunks, int3, pf_int8, uint32_t(cuts), n, draw, why.c_str());
                  std::exit(1);
                }
                ++walks;
              }
            }
  // orders the facts forbid: blocks in two parts with the chunks' units in turn - another chunk's first part writes the
  // scratch between a chunk's two; and a chunk so far ahead that it asks for experts the one behind still reads
  for (const bool int3 : {false, true}) {
    const Qwen4Walk w{.int3 = int3, .ahead = true, .cuts = Cuts::All};
    const uint32_t n = uint32_t(qwen4_facts(w)[0].size());
    CHECK(!qwen4_replay(w, turns(2, 4, n, 0)).empty());
    CHECK(!qwen4_replay(w, turns(2, 4, n, 24)).empty());
  }
  return walks;
}

// Without a cut and with those where rows cross, the order is the one of chunks that stand a unit apart: each chunk's
// step behind more than one further step of the chunk before.
void qwen4_plain_order() {
  using mqb::prefill::Cuts;
  for (const bool int3 : {false, true})
    for (const uint32_t chunks : {1u, 2u, 3u, 4u}) {
      Qwen4Walk w{.chunks = chunks, .int3 = int3, .ahead = true};
      const Units none = qwen4_facts(w);
      w.cuts = Cuts::Crossings;
      const Units crossings = qwen4_facts(w);
      const std::array<Units, mqb::prefill::kCuts> forms{none, crossings, crossings};
      const mqb::prefill::Order o = mqb::prefill::order(forms, 4);
      const Units& taken = o.cuts == Cuts::None ? none : crossings;
      CHECK(o.steps == turns(chunks, 4, uint32_t(taken[0].size()), 1));
    }
}
uint32_t muse_walks() {
  uint32_t walks = 0;
  for (const uint32_t chunks : {1u, 2u, 3u, 5u})
    for (const bool act_int8 : {false, true})
      for (const bool sums_int8 : {false, true})
        for (const uint32_t n : {300u, 1536u, 1792u}) {   // 300 rows: a whole chunk
          std::string why;
          for (uint32_t draw = 0; draw < kDraws && why.empty(); ++draw) why = muse_replay(2, chunks, act_int8, sums_int8, n, draw);
          if (!why.empty()) {
            std::fprintf(stderr, "Muse, %u chunks, int8 activations %d, int8 sums %d, %u rows: %s\n", chunks, act_int8,
                         sums_int8, n, why.c_str());
            std::exit(1);
          }
          ++walks;
        }
  return walks;
}
}  // namespace

int main() {
  muse_scales();
  // The checker itself: a read without an order to a write is found, and a wait for nothing.
  {
    Record rec(2);
    rec.launch(0, {{cell(address(0, 0, kAct)), true, 7}});
    rec.launch(1, {{cell(address(0, 0, kAct)), false, 7}});
    CHECK(!run(rec).empty());
    Record ordered(2);
    ordered.launch(0, {{cell(address(0, 0, kAct)), true, 7}});
    ordered.signal(0, 3);
    ordered.wait(1, 3);
    ordered.launch(1, {{cell(address(0, 0, kAct)), false, 7}});
    CHECK_EQ(run(ordered), std::string());
    Record stuck(1);
    stuck.wait(0, 9);
    CHECK(!run(stuck).empty());
  }
  // The recorder, for every number of cards, chunks and order.
  uint32_t walks = 0;
  for (const uint32_t cards : {1u, 2u, 4u, 8u})
    for (const uint32_t lanes : {1u, 2u, 4u})
      for (const uint32_t chunks : {1u, 2u, 3u, 5u})
        for (const uint32_t stagger : {0u, 1u})
          for (const uint32_t rows : {12u, 64u, 67u}) {   // 12 rows: a whole chunk, every row on every card
            const Model m{cards, lanes, 4, rows};
            const std::string why = record_and_run(m, chunks, stagger);
            if (!why.empty()) {
              std::fprintf(stderr, "%u cards, %u lanes, %u chunks, stagger %u, %u rows: %s\n", cards, lanes, chunks,
                           stagger, rows, why.c_str());
              return 1;
            }
            ++walks;
          }
  // Recorded without the wait for a card's own copy of its finished rows, a card writes its activations again while
  // that copy may still read them.
  for (const uint32_t cards : {2u, 4u, 8u}) {
    Model m{cards, 2, 4, 64};
    m.own_copy_waited = false;
    const std::string why = record_and_run(m, 2, 0);
    CHECK(why.find("still reads it") != std::string::npos || why.find("while another list writes it") != std::string::npos);
  }
  // Rows their sender keeps: no card waits for its own copy of them, the chunk's end does. A sender that writes
  // them again all the same writes while that copy may still read them.
  for (const uint32_t cards : {2u, 4u, 8u})
    for (const uint32_t lanes : {1u, 2u}) {
      Model m{cards, lanes, 4, 64};
      m.tail_kept = true;
      CHECK_EQ(record_and_run(m, 5, 0), std::string());
      m.kept_written = true;
      const std::string why = record_and_run(m, 5, 0);
      CHECK(why.find("still reads it") != std::string::npos || why.find("while another list writes it") != std::string::npos);
    }
  // The work throws at a middle step, the other cards' waits of that step recorded: the lists are abandoned once and
  // the exception goes on.
  for (const uint32_t cards : {1u, 2u, 4u, 8u}) {
    Model m{cards, 2, 4, 64};
    m.throw_at = 3;
    Record rec(cards);
    S::Exchange x({cards, 2, m.units, kGroups}, rec,
                  [](uint32_t card, uint32_t lane, uint32_t buffer) { return address(card, lane, buffer); });
    bool threw = false;
    try {
      x.walk(
          3, turns(3, 2, 2 * m.units, 0), [&](uint32_t card, uint32_t chunk, uint32_t step, S::Exchange::At& at) { return m.work(rec, card, chunk, step, at); },
          [](uint32_t) { return true; });
    } catch (const std::runtime_error&) {
      threw = true;
    }
    CHECK(threw);
    CHECK_EQ(rec.abandoned, 1u);
  }
  // Tails are recorded behind every chunk's steps, chunk after chunk, and the chunks end there.
  {
    Record rec(2);
    S::Exchange x({2, 2, 1, 1}, rec, [](uint32_t card, uint32_t lane, uint32_t buffer) { return address(card, lane, buffer); });
    std::vector<uint32_t> order;
    x.walk(
        2, turns(2, 2, 2, 0),
        [&](uint32_t card, uint32_t chunk, uint32_t step, S::Exchange::At&) {
          if (card == 0) order.push_back(chunk * 10 + step);
          return step < 1;
        },
        [](uint32_t) { return true; },
        [&](uint32_t card, uint32_t chunk, S::Exchange::At&) {
          if (card == 0) order.push_back(100 + chunk);
        });
    CHECK(order == (std::vector<uint32_t>{0, 10, 1, 11, 100, 101}));
    CHECK_EQ(run(rec), std::string());
  }
  // A block of rows rounded up into another card's rows is refused.
  {
    Record rec(2);
    S::Exchange x({2, 1, 1, 1}, rec, [](uint32_t card, uint32_t lane, uint32_t buffer) { return address(card, lane, buffer); });
    const S split(2, {.min_rows = 16, .step = 4}, 24);   // the cut at 12: not a multiple of 8
    bool refused = false;
    try {
      x.walk(
          1, turns(1, 1, 1, 0),
          [&](uint32_t, uint32_t, uint32_t, S::Exchange::At& at) {
            at.send(S::Crossing{0, 0, split.plan(S::Kind::Finished), {{kAct, kAct, 0, 0, kRowBytes, 0, 0, 8}}, S::Dst::Free});
            return false;
          },
          [](uint32_t) { return true; });
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    CHECK(refused);
  }
  walks += muse_walks();
  walks += qwen38_walks();
  walks += inkling_walks();
  walks += qwen4_walks();
  qwen4_plain_order();
  std::printf("ubers_meer_exchange_test: %u walks OK\n", walks);
  return 0;
}
