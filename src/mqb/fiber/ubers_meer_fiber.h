// Which rows of a prompt chunk each card computes itself, where every card would otherwise compute the same rows, and
// which rows the cards then send each other, in which form.
//
// Where several cards share one copy of a model, each holds its share of every weight matrix, so the big matrix
// products divide by themselves. The work between them (norms, residual adds, scales, gates) reads whole rows and
// would run over every row on every card. A split chunk gives each card a run of the rows, in rank order. Two kinds of
// rows then cross:
//   - of a partial sum (each card's share of a row-parallel product), the rows another card reads: that card adds
//     every card's part of those rows, in rank order, and runs the work on them;
//   - of that work's output, a card's own rows: the other cards' column-split products read every row.
// plan() lists every such copy of a crossing point: who sends which rows of which kind to whom. An engine records one
// copy an entry and learns nothing else about how rows travel. One card is the case with an empty list.
// A model hands in its rule (from how many rows on, the grid the cuts fall on, the rows a row reads behind itself;
// model/settings.h, by the number of cards) and the bytes a row of each kind; the answers here are the same for every
// model, pass and request count.
//
// The exchange itself is recorded here too, once for every model (Exchange): the copies between the cards, their waits
// and their signals. In which order the units of the chunks in flight are recorded it is told (XMXCaesar finds it:
// mqb/prefill/order.h). A model's adapter names its crossings (which buffers, how
// many bytes a row) and runs its own launches; it holds no event, no wait and no copy, and no line of it says how
// many cards there are. Four rules are kept in this one place:
//   - a card reads another card's rows only after that card's copy of them has ended;
//   - a card writes over rows it sent only after its own copy of them has ended;
//   - a copy writes into a card's buffer only after that card has stopped using it for something else, where the
//     crossing says it does (Crossing::dst);
//   - a chunk takes a lane only after the chunk that had it has ended on every card.
//
// It also answers in which form a partial sum's rows cross: as bf16 rows, or as int8 rows with one fp32 scale a row
// and 64 columns, 1.06 bytes a value. `l0` is lossless and crosses bf16 rows; on `--prefill-backend l0-int8` a model
// hands in the form that is faster there and keeps its answers. Every part of an int8 sum is quantised, the card's
// own too, and each card adds the same operands in rank order (kernels/cards/prompt_int8_rows.cl cards_prompt_int8_rows_sum): the residual
// rows are the same bits on every card, and a row's bits do not depend on which card adds it or on the chunk it is in.
// B70_TP_I8_SUMS replaces the model's own form for a run: 0 bf16 rows, 1 int8 rows, on either pass.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <span>
#include <stdexcept>
#include <utility>
#include <string>
#include <string_view>
#include <vector>

#include "model/settings.h"

namespace mqb::fiber {

class UbersMeerFiber {
 public:
  struct Rule {
    // A chunk of fewer rows stays whole: every card computes every row. And one of more than `max_rows`; 0: no
    // upper end.
    uint32_t min_rows = 0, max_rows = 0;
    // A cut is a multiple of `step`, the cards' even share rounded down (the odd rows go to the last card).
    uint32_t step = 1;
    // From `tile_rows` rows on a cut is instead the multiple of `tile` nearest the even share: a product that pads
    // its rows to whole tiles then writes no row of the next card's. 0: no tiles.
    uint32_t tile = 0, tile_rows = 0;
    // The rows before its own that a card's rows read, inside the same prompt (a convolution's reach).
    uint32_t back = 0;
    // Each prompt's last rows that every card reads (the state its next call starts from).
    uint32_t last = 0;
  };
  // The grid of the model's settings for `cards` cards sharing a copy (prompt.row_split): where a chunk of any
  // length is cut. One card needs none.
  static Rule grid(const model::BySplit<model::RowSplit>& by_split, uint32_t cards) {
    if (cards < 2) return {};
    const model::RowSplit& s = by_split.at(cards);
    return {0, 0, s.step, s.tile, s.tile_rows, s.back, s.last};
  }
  // The model's rule on a prompt pass for the chunks of a walk of `chunks` chunks: the grid, for the chunks of the
  // rows the pass names. A pass that names none, a walk of more chunks than it names and a number of cards the
  // settings hold no row split for keep every chunk whole.
  static Rule rule(const model::BySplit<model::RowSplit>& by_split, uint32_t cards, bool int8_pass, uint32_t chunks) {
    const model::RowSplit* const s = cards > 1 ? by_split.find(cards) : nullptr;
    const model::RowRange* const on = s ? s->rows(int8_pass) : nullptr;
    Rule r = s ? grid(by_split, cards) : Rule{};
    if (!on || (on->max_chunks && chunks > *on->max_chunks)) {   // no chunk has the rows
      r.min_rows = UINT32_MAX;
      return r;
    }
    r.min_rows = on->min_rows, r.max_rows = on->max_rows.value_or(0);
    return r;
  }

  struct Rows {
    uint32_t first = 0, count = 0;
    constexpr uint32_t end() const { return first + count; }
    constexpr bool operator==(const Rows&) const = default;
  };
  // What an entry of the plan carries: a partial sum's rows, which the receiver adds to every card's part of them, or
  // finished rows, which it reads as they are.
  enum class Kind { Sum, Finished };
  struct Copy {
    uint32_t from = 0, to = 0;
    Rows rows;
    Kind kind = Kind::Sum;
    constexpr bool operator==(const Copy&) const = default;
  };

  UbersMeerFiber() = default;
  UbersMeerFiber(uint32_t cards, const Rule& rule, uint32_t rows)
      : rule_(rule), cards_(cards), rows_(rows), cuts_(cuts_of(cards, rule, rows)) {}
  // A chunk of `rows` rows on the `cards` cards sharing a copy of the model with these settings, on the lossless
  // prompt pass or the int8 one, in a walk of `chunks` chunks (rule()).
  static UbersMeerFiber of(const model::Settings& settings, uint32_t cards, uint32_t rows, bool int8_pass,
                                 uint32_t chunks) {
    return {cards, rule(settings.prompt.row_split, cards, int8_pass, chunks), rows};
  }
  // A chunk of `rows` rows every one of the `cards` cards computes whole.
  static UbersMeerFiber whole(uint32_t cards, uint32_t rows) {
    UbersMeerFiber w;
    w.cards_ = cards, w.rows_ = rows;
    return w;
  }

  // The first rows of cards 1 .. cards - 1 of a chunk of `rows` under `rule`; none: the chunk stays whole.
  static std::vector<uint32_t> cuts_of(uint32_t cards, const Rule& rule, uint32_t rows) {
    if (cards < 2 || rows < rule.min_rows || (rule.max_rows && rows > rule.max_rows)) return {};
    const bool tiles = rule.tile && rows >= rule.tile_rows;
    std::vector<uint32_t> cuts;
    for (uint32_t i = 1; i < cards; ++i) {
      const uint64_t share = uint64_t(i) * rows;   // x cards
      const uint64_t tile2 = 2ull * cards * rule.tile;   // a tile, x 2 cards
      const uint32_t cut = tiles ? uint32_t((2 * share + tile2 / 2) / tile2) * rule.tile
                                 : uint32_t(share / cards) / rule.step * rule.step;
      if (cut == 0 || cut >= rows || (!cuts.empty() && cut <= cuts.back())) return {};   // a card without rows
      cuts.push_back(cut);
    }
    return cuts;
  }
  // Two cards: card 0's rows of a chunk of `rows`; 0: whole.
  static uint32_t cut_of(const Rule& rule, uint32_t rows) {
    const std::vector<uint32_t> cuts = cuts_of(2, rule, rows);
    return cuts.empty() ? 0 : cuts[0];
  }

  uint32_t cards() const { return cards_; }
  uint32_t rows() const { return rows_; }
  bool split() const { return !cuts_.empty(); }
  std::span<const uint32_t> cuts() const { return cuts_; }
  // The rows card `rank` computes itself; a whole chunk's, every row.
  Rows own(uint32_t rank) const {
    if (!split()) return {0, rows_};
    const uint32_t first = rank == 0 ? 0 : cuts_[rank - 1], end = rank + 1 == cards_ ? rows_ : cuts_[rank];
    return {first, end - first};
  }

  // The rows of a partial sum that card `rank` reads, in order and merged: its own, the rule's `back` rows before its
  // first inside that row's prompt, and every prompt's `last` rows. `prompts`: each prompt's rows of the chunk, in
  // order (none: the chunk is one prompt's). A whole chunk: every row.
  std::vector<Rows> reads(uint32_t rank, std::span<const Rows> prompts = {}) const {
    if (!split()) return {{0, rows_}};
    const Rows whole{0, rows_};
    if (prompts.empty()) prompts = {&whole, 1};
    std::vector<Rows> out;
    const Rows mine = own(rank);
    for (const Rows& p : prompts) {
      const uint32_t first = std::max(p.first, mine.first), end = std::min(p.end(), mine.end());
      const uint32_t behind = first < end ? std::min(rule_.back, first - p.first) : 0;
      if (first < end) out.push_back({first - behind, end - first + behind});
      if (const uint32_t last = std::min(p.count, rule_.last)) out.push_back({p.end() - last, last});
    }
    std::ranges::sort(out, {}, &Rows::first);
    std::vector<Rows> merged;
    for (const Rows& r : out) {
      if (!merged.empty() && r.first <= merged.back().end())
        merged.back().count = std::max(merged.back().end(), r.end()) - merged.back().first;
      else
        merged.push_back(r);
    }
    return merged;
  }

  // The rows of a partial sum that card `rank` reads and no other card does: what it need not send.
  std::vector<Rows> reads_alone(uint32_t rank, std::span<const Rows> prompts = {}) const {
    std::vector<Rows> out = reads(rank, prompts);
    for (uint32_t other = 0; other < cards_; ++other) {
      if (other == rank) continue;
      for (const Rows& cut : reads(other, prompts)) {
        std::vector<Rows> left;
        for (const Rows& r : out) {
          if (cut.first > r.first) left.push_back({r.first, std::min(cut.first, r.end()) - r.first});
          if (cut.end() < r.end()) {
            const uint32_t first = std::max(cut.end(), r.first);
            left.push_back({first, r.end() - first});
          }
        }
        std::erase_if(left, [](const Rows& r) { return r.count == 0 || r.count > UINT32_MAX / 2; });
        out = std::move(left);
      }
    }
    return out;
  }

  // The card that computes row `row` itself (a whole chunk: card 0 stands for every card).
  uint32_t owner(uint32_t row) const {
    uint32_t rank = 0;
    while (rank < cuts_.size() && row >= cuts_[rank]) ++rank;
    return rank;
  }
  // Given rows from the cards that computed them to card `to`: one entry a card that owns a part of them (none for
  // `to`'s own part). A whole chunk: none, every card holds every row.
  std::vector<Copy> from_owners(Rows rows, uint32_t to, Kind kind = Kind::Finished) const {
    std::vector<Copy> out;
    for (uint32_t from = 0; split() && from < cards_; ++from) {
      const Rows mine = own(from);
      const uint32_t first = std::max(rows.first, mine.first), end = std::min(rows.end(), mine.end());
      if (from != to && first < end) out.push_back({from, to, {first, end - first}, kind});
    }
    return out;
  }
  // The `n` rows before each card's first, to that card: what a card's first rows read behind themselves. They come
  // from whichever cards computed them, also where `n` rows span two cards.
  std::vector<Copy> rows_before(uint32_t n) const {
    std::vector<Copy> out;
    for (uint32_t to = 1; split() && to < cards_; ++to) {
      const uint32_t first = own(to).first, back = std::min(n, first);
      for (const Copy& c : from_owners({first - back, back}, to)) out.push_back(c);
    }
    return out;
  }
  // Given rows to every card that did not compute them (a chunk's last rows, which every card keeps; the head's row).
  std::vector<Copy> rows_to_all(Rows rows) const {
    std::vector<Copy> out;
    for (uint32_t to = 0; to < cards_; ++to)
      for (const Copy& c : from_owners(rows, to)) out.push_back(c);
    return out;
  }
  // Given rows from each card to every other: rows every card holds a part of (a partial sum's, of a whole chunk
  // or of the head's row).
  std::vector<Copy> to_others(Rows rows, Kind kind = Kind::Sum) const {
    std::vector<Copy> out;
    for (uint32_t from = 0; from < cards_; ++from)
      for (uint32_t to = 0; to < cards_; ++to)
        if (from != to) out.push_back({from, to, rows, kind});
    return out;
  }
  // The plan's entries of one kind.
  std::vector<Copy> plan(Kind kind, std::span<const Rows> prompts = {}) const {
    std::vector<Copy> out;
    for (const Copy& c : plan(prompts))
      if (c.kind == kind) out.push_back(c);
    return out;
  }

  // Every copy of one crossing point, each card to every other directly: of the partial sum, to each card the rows it
  // reads (a whole chunk: every row to every card); of the finished rows of a split chunk, each card's own to every
  // other. Ordered by sender, then receiver, the sum's rows before the finished ones. One card: none.
  std::vector<Copy> plan(std::span<const Rows> prompts = {}) const {
    std::vector<Copy> out;
    for (uint32_t from = 0; from < cards_; ++from)
      for (uint32_t to = 0; to < cards_; ++to) {
        if (to == from) continue;
        for (const Rows& r : reads(to, prompts)) out.push_back({from, to, r, Kind::Sum});
        if (split()) out.push_back({from, to, own(from), Kind::Finished});
      }
    return out;
  }
  // The entries of `plan` that card `from` sends, of one kind.
  static std::vector<Copy> sent(std::span<const Copy> plan, uint32_t from, Kind kind) {
    std::vector<Copy> out;
    for (const Copy& c : plan)
      if (c.from == from && c.kind == kind) out.push_back(c);
    return out;
  }
  // The bytes card `rank` sends at one crossing point: the plan's rows of the sum at `sum_row` bytes a row, its
  // finished rows at `out_row`.
  size_t sent_bytes(uint32_t rank, size_t sum_row, size_t out_row, std::span<const Rows> prompts = {}) const {
    size_t bytes = 0;
    for (const Copy& c : plan(prompts))
      if (c.from == rank) bytes += size_t(c.rows.count) * (c.kind == Kind::Sum ? sum_row : out_row);
    return bytes;
  }

  // The form of a partial sum's rows as they cross.
  enum class Form { Bf16, Int8 };
  static constexpr uint32_t kI8Group = 64;   // the columns under one scale of an int8 row
  // the bytes of a packed row of `width` values: its int8 values, then its scales
  static constexpr size_t int8_row_bytes(uint32_t width) { return width + size_t(width / kI8Group) * 4; }
  static constexpr size_t row_bytes(Form form, uint32_t width) {
    return form == Form::Int8 ? int8_row_bytes(width) : size_t(width) * 2;
  }
  static int& sums_flag() {   // B70_TP_I8_SUMS; -1: the model's own
    static int flag = [] {
      const char* e = std::getenv("B70_TP_I8_SUMS");
      if (!e) return -1;
      const std::string v = e;
      if (v != "0" && v != "1") throw std::runtime_error("B70_TP_I8_SUMS: 0 or 1, not '" + v + "'");
      return v == "1" ? 1 : 0;
    }();
    return flag;
  }
  // Whether the sums cross as int8 rows: what the model takes on this pass (`by_default`), or B70_TP_I8_SUMS.
  static bool sums_int8(bool by_default) { return sums_flag() < 0 ? by_default : sums_flag() == 1; }
  // ... by the model's settings for `cards` cards sharing a copy and the pass. One card has no sums to cross.
  static bool sums_int8(const model::BySplit<model::Exchange>& by_split, uint32_t cards, bool int8_pass) {
    return cards > 1 && sums_int8(by_split.at(cards).sums(int8_pass) == model::SumForm::Int8);
  }
  static Form sum_form(bool int8_by_default) { return sums_int8(int8_by_default) ? Form::Int8 : Form::Bf16; }
  static void set_sums_flag(int flag) { sums_flag() = flag; }   // the host plan tests' seam


  // ---- the exchange ----------------------------------------------------------------------------------------------

  // The rows of one buffer as they cross. A buffer is a number of the model's adapter; rows are {first, count} beside
  // the piece (Copy::rows).
  struct Piece {
    uint32_t src = 0, dst = 0;             // read on the sending card, written on the receiving one
    size_t src_at = 0, dst_at = 0;         // bytes before row 0 (a landing slot, scales behind a chunk's rows)
    size_t row_bytes = 0;                  // the bytes of a row that are copied
    size_t src_pitch = 0, dst_pitch = 0;   // bytes from a row to the next; 0: row_bytes
    uint32_t pad = 1;                      // the rows rounded up to a multiple of it (a block of whole tiles)
    // bytes further into the destination for each other card before the sender: a landing of its own for every
    // card that sends to the receiver (0: one landing, for a crossing only one card sends to it in)
    size_t dst_by_sender = 0;
  };
  // One crossing of one point of a chunk: who sends which rows to whom - the plan's entries of a kind, or given rows
  // (rows_before, rows_to_all) - and the pieces those rows are made of.
  // Whether a receiving card's commands before its own send() of the crossing still read or write the destination.
  // Busy: the copies into a card start once that card has reached its send(). Free: nothing of the receiver before
  // the rows arrive uses the destination - a landing no launch writes, whose rows of an earlier crossing the receiver
  // has read before this crossing's sender can have its rows.
  enum class Dst { Free, Busy };
  // What a sending card does with the rows it sent. Rewritten: its commands behind its arrive() of the crossing may
  // write them again, so that arrive waits for the card's own copy. Kept: it writes them again only behind its
  // arrive() of a later crossing in which a card that read these rows sends - that card's rows vouch for the copy -
  // or in the chunk that takes the lane next; arrive() then waits for the other cards' rows alone, and the chunk's
  // end for the copy.
  enum class Src { Rewritten, Kept };
  struct Crossing {
    Crossing(uint32_t point, uint32_t group, std::vector<Copy> rows, std::vector<Piece> pieces, Dst dst,
             Src src = Src::Rewritten)
        : point(point), group(group), rows(std::move(rows)), pieces(std::move(pieces)), dst(dst), src(src) {}
    uint32_t point;          // the chunk's crossing point, 0 .. Shape::points - 1 (a unit, or a model's own count)
    uint32_t group;          // which of the model's kinds of crossing, 0 .. Shape::groups - 1
    std::vector<Copy> rows;
    std::vector<Piece> pieces;
    Dst dst;
    Src src;
  };
  // A partial sum's crossing in either form: `width`-wide bf16 rows from the buffer `bf16`, or int8 rows from the
  // buffer `int8` with their scales `scales_at` bytes behind the first row, in the source and in the landing alike.
  // They land in the buffer `landing`, `landing_at` bytes in, each sending card `by_sender` bytes further than the
  // one before. The destination is free: a landing no launch writes.
  struct SumBuffers {
    uint32_t bf16 = 0, int8 = 0, landing = 0;
    size_t scales_at = 0;
  };
  static Crossing sum_crossing(uint32_t point, uint32_t group, std::vector<Copy> rows, Form form, uint32_t width,
                               const SumBuffers& b, size_t landing_at, size_t by_sender = 0,
                               Src src = Src::Rewritten) {
    Crossing c{point, group, std::move(rows), {}, Dst::Free, src};
    if (form == Form::Int8) {
      c.pieces = {{b.int8, b.landing, 0, landing_at, width, 0, 0, 1, by_sender},
                  {b.int8, b.landing, b.scales_at, landing_at + b.scales_at, size_t(width / kI8Group) * 4, 0, 0, 1,
                   by_sender}};
    } else {
      c.pieces = {{b.bf16, b.landing, 0, landing_at, size_t(width) * 2, 0, 0, 1, by_sender}};
    }
    return c;
  }
  // Unit `unit`'s partial sums of a chunk whose buffers hold `lane_rows` rows, sent `to` the other cards. `landing` holds
  // two landings of every other card's rows, taken by the unit's parity: the receiver has added the rows of the unit two
  // before when this unit's sender has the receiver's rows of the unit between.
  static Crossing unit_sums(uint32_t unit, uint32_t group, std::vector<Copy> to, uint32_t cards, Form form, uint32_t width,
                            uint32_t lane_rows, uint32_t bf16, uint32_t int8, uint32_t landing) {
    const size_t one = size_t(lane_rows) * width * 2;
    return sum_crossing(unit, group, std::move(to), form, width, {bf16, int8, landing, size_t(lane_rows) * width},
                        size_t(unit & 1u) * (cards - 1) * one, one);
  }

  // The cards' command lists and events as the recorder needs them. One implementation over Level Zero serves every
  // model (mqb/fiber/ubers_meer_fiber_lists.h); a test's implementation writes down what it is given.
  struct Lists {
    virtual ~Lists() = default;
    // Before a walk, the lists idle: the events 0 .. events - 1 are reset; `timeout_ns` bounds every wait of the host
    // until the next call.
    virtual void prepare(uint32_t events, uint64_t timeout_ns) = 0;
    // Lists that wait for rows which will not come go on; false: not within the bound.
    virtual bool release() noexcept = 0;
    // Every list has ended, each within the bound; false: one has not. A recorder that runs nothing has none.
    virtual bool ended() noexcept { return true; }
    // The host waits for an event within the bound; false: it ran out.
    virtual bool host_wait(uint32_t event) const = 0;
    // Whether an event is signalled now.
    virtual bool signalled(uint32_t event) const = 0;
    // compute list of `card`: the event is signalled once every earlier command of the list has ended; copy lists
    // wait for it (copy_wait)
    virtual void signal(uint32_t card, uint32_t event) = 0;
    // the same, for the end of a chunk on `card`: compute lists wait for it (wait_done), and the host
    virtual void signal_done(uint32_t card, uint32_t event) = 0;
    virtual void wait_done(uint32_t card, uint32_t event) = 0;
    // compute list of `card`: every later command waits for the event of a copy list (copy_signal)
    virtual void wait(uint32_t card, uint32_t event) = 0;
    // copy list of `card`: every later copy waits for the event
    virtual void copy_wait(uint32_t card, uint32_t event) = 0;
    // copy list of `from`: `count` rows of row_bytes, the pitches from a row to the next, into card `to`'s memory
    virtual void copy(uint32_t from, uint32_t to, void* dst, const void* src, size_t row_bytes, size_t dst_pitch,
                      size_t src_pitch, uint32_t count) = 0;
    // copy list of `card`: the event is signalled once every earlier copy of the list has ended; compute lists
    // wait for it (wait)
    virtual void copy_signal(uint32_t card, uint32_t event) = 0;
    // One crossing on the copy list of `from`: its copies wait for `waits` and `sent` is signalled once the last has
    // ended; `waiters` are the cards whose compute lists wait for it (wait). The steps above in turn.
    struct CopyRows {
      uint32_t to = 0;
      void* dst = nullptr;
      const void* src = nullptr;
      size_t row_bytes = 0, dst_pitch = 0, src_pitch = 0;
      uint32_t count = 0;
    };
    virtual void cross(uint32_t from, std::span<const uint32_t> waits, std::span<const CopyRows> copies, uint32_t sent,
                       std::span<const uint32_t> /*waiters*/) {
      for (const uint32_t w : waits) copy_wait(from, w);
      for (const CopyRows& c : copies) copy(from, c.to, c.dst, c.src, c.row_bytes, c.dst_pitch, c.src_pitch, c.count);
      copy_signal(from, sent);
    }
    // The native handle of `card`'s copy list, for copies that are no exchange between cards (Exchange::At::beside);
    // null: the card has none.
    virtual void* copy_list(uint32_t card) = 0;
    // A walk failed with some cards' commands recorded and others' not: every list that waits for an event goes on,
    // and has ended or is given up on within a bound when this returns.
    virtual void abandon() noexcept = 0;
  };
  // The tests' switch: a walk stops with an exception in the part (one card's work of one step) that counts `parts`
  // down to 0 - before the part's work, or (`inside`) behind its first send or arrive, some of the card's commands
  // and waits recorded, as a kernel binary missing at its first use leaves them.
  struct WalkStop {
    uint32_t parts = 0;
    bool inside = false;
  };
  struct Shape {
    uint32_t cards = 1;
    uint32_t lanes = 1;    // the chunks in flight (the model's settings): chunk c has lane c % lanes
    uint32_t points = 1;   // a chunk's crossing points
    uint32_t groups = 1;   // the model's kinds of crossing
    // The host waits for a chunk's end on a card (done_event): every chunk signals it. Otherwise only a chunk whose
    // lane a later chunk of the walk takes.
    bool host_ends = false;
  };

  class Exchange {
   public:
    // `base(card, lane, buffer)`: where the adapter's buffer is.
    Exchange(const Shape& shape, Lists& lists, std::function<void*(uint32_t card, uint32_t lane, uint32_t buffer)> base)
        : shape_(shape), lists_(lists), base_(std::move(base)), sent_(shape.cards) {
      if (shape.cards == 0 || shape.lanes == 0)
        throw std::invalid_argument("UbersMeerFiber::Exchange: no card or no lane");
    }
    // The events a walk of `chunks` chunks takes: 0 .. events - 1 of the lists' pool.
    static uint32_t events(const Shape& s, uint32_t chunks) { return chunks * per_chunk(s) * s.cards; }
    // The recorder of a walk of `chunks` chunks on lists made ready for it: their events reset, their waits bounded
    // by `timeout_ns`; `stop` is the walk's test seam.
    static Exchange prepared(const Shape& shape, Lists& lists, uint32_t chunks, uint64_t timeout_ns,
                             std::function<void*(uint32_t card, uint32_t lane, uint32_t buffer)> base,
                             WalkStop* stop = nullptr) {
      lists.prepare(events(shape, chunks), timeout_ns);
      Exchange x(shape, lists, std::move(base));
      x.stop_at(stop);
      return x;
    }
    // How many of a chunk's crossings `card`'s copies have ended in so far: where a walk that hangs stands.
    static uint32_t sent(const Shape& s, const Lists& lists, uint32_t chunk, uint32_t card) {
      uint32_t n = 0;
      for (uint32_t c = 0; c < s.points * s.groups; ++c)
        n += lists.signalled((chunk * per_chunk(s) + c * 2 + 1) * s.cards + card) ? 1 : 0;
      return n;
    }
    // A chunk's last command on `card` has ended (the host's bounded waits). One card has the event only where the
    // host waits for chunks' ends (Shape::host_ends): else its list has ended.
    uint32_t done_event(uint32_t chunk, uint32_t card) const {
      return (chunk * per_chunk(shape_) + shape_.points * shape_.groups * 2) * shape_.cards + card;
    }
    // `card`'s commands before it sent in the crossing have ended.
    uint32_t ready_event(uint32_t chunk, const Crossing& c, uint32_t card) const { return event(chunk, c, false, card); }
    const Shape& shape() const { return shape_; }
    void stop_at(WalkStop* stop) { stop_ = stop; }

    // One card inside one chunk: what a model's launches are handed.
    class At {
     public:
      uint32_t card() const { return card_; }
      uint32_t chunk() const { return chunk_; }
      uint32_t lane() const { return chunk_ % x_.shape_.lanes; }
      // This card's commands so far wrote its rows of the crossing, and were its last to use the crossing's
      // destination for something else: its rows go to the cards the entries name. Every card of a crossing calls
      // it, one with no rows to send too where the destination is Dst::Busy.
      void send(const Crossing& c) {
        x_.send(card_, chunk_, c);
        x_.stop_inside();
      }
      // The commands behind this read other cards' rows of the crossing, or write over the rows this card sent:
      // every sending card's copies of it have ended, this card's own too (unless it keeps them: Src::Kept).
      void arrive(const Crossing& c) {
        x_.arrive(card_, chunk_, c);
        x_.stop_inside();
      }
      // Copies that are no exchange between cards but run on this card's copy list (a model's host experts, a
      // hook's stores): `f(list)` appends them to the list's native handle, in the order of the crossings recorded
      // around it. No chunk's end waits for them: what reads or overwrites their rows is ordered by the model.
      template <class F>
      void beside(F&& f) {
        f(x_.lists_.copy_list(card_));
      }

     private:
      friend class Exchange;
      At(Exchange& x, uint32_t card, uint32_t chunk) : x_(x), card_(card), chunk_(chunk) {}
      Exchange& x_;
      uint32_t card_, chunk_;
    };

    // The chunks 0 .. chunks - 1, at most Shape::lanes in flight, step by step: `order` names the chunk each step is
    // the next one of (mqb/prefill/order.h). `work(card, chunk, step, at)` records one card's commands of a step and
    // returns whether the chunk has a further step (every card the same answer). A chunk takes its lane once the chunk
    // that had it has ended on every card, and ends once every row it sent has left.
    // `ended(chunk)` runs on the host when a chunk's last step is recorded; false: no further chunk starts.
    // `tail(card, chunk, at)`, where given, records each chunk's last commands behind every chunk's steps, chunk
    // after chunk, and the chunks end there: commands that use what the other chunks' steps still hold. With it a
    // walk has no more chunks than lanes.
    // Returns the chunks that ran. An exception out of `work` or `ended` leaves some cards' commands recorded and
    // others' not: the lists are abandoned (Lists::abandon) before it goes on.
    template <class Work, class Ended>
    uint32_t walk(uint32_t chunks, std::span<const uint32_t> order, Work&& work, Ended&& ended,
                  const std::function<void(uint32_t card, uint32_t chunk, At& at)>& tail = {}) {
      if (tail && chunks > shape_.lanes)
        throw std::invalid_argument("UbersMeerFiber::Exchange: tails behind a walk of more chunks than lanes");
      const struct Abandon {
        Lists& lists;
        int thrown = std::uncaught_exceptions();
        ~Abandon() {
          if (std::uncaught_exceptions() > thrown) lists.abandon();
        }
      } abandon{lists_};
      walk_chunks_ = chunks;
      std::vector<uint32_t> steps(chunks, 0);
      std::vector<bool> done(chunks, false);
      uint32_t run = chunks;
      for (const uint32_t h : order) {
        if (h >= run && h < chunks) continue;   // no further chunk starts
        if (h >= chunks || done[h] || (h > 0 && steps[h - 1] == 0) || (h >= shape_.lanes && !done[h - shape_.lanes]))
          throw std::logic_error("UbersMeerFiber::Exchange: a step of a chunk that has ended or cannot begin yet");
        bool more = false;
        for (uint32_t card = 0; card < shape_.cards; ++card) {
          At at(*this, card, h);
          if (steps[h] == 0) begin(card, h);
          if (stop_ && stop_->parts > 0 && --stop_->parts == 0) {
            if (!stop_->inside) stopped();
            stop_inside_ = true;
          }
          const bool m = work(card, h, steps[h], at);
          stop_inside();   // a part without a crossing
          if (card > 0 && m != more)
            throw std::logic_error("UbersMeerFiber::Exchange: the cards differ on a chunk's steps");
          more = m;
          if (!more && !tail) end(card, h);
        }
        ++steps[h];
        if (more) continue;
        done[h] = true;
        if (!ended(h)) {   // the chunks that have begun still end
          uint32_t last = h + 1;
          while (last < run && steps[last] > 0) ++last;
          run = last;
        }
      }
      for (uint32_t h = 0; h < run; ++h)
        if (!done[h]) throw std::logic_error("UbersMeerFiber::Exchange: the order ends before a chunk does");
      for (uint32_t h = 0; tail && h < run; ++h)
        for (uint32_t card = 0; card < shape_.cards; ++card) {
          At at(*this, card, h);
          tail(card, h, at);
          end(card, h);
        }
      return run;
    }

    // Bytes that cross once outside a walk, the lists idle (a chunk's rows one card holds and another reads behind
    // the walk): `from`'s at `src` into `to`'s at `dst`. `to`'s compute list goes on once they have arrived.
    struct Once {
      uint32_t from = 0, to = 0;
      const void* src = nullptr;
      void* dst = nullptr;
      size_t bytes = 0;
    };
    static void once(Lists& lists, uint32_t cards, uint64_t timeout_ns, std::span<const Once> blocks) {
      if (blocks.empty()) return;
      const Shape shape{cards, 1, 1, uint32_t(blocks.size())};
      Exchange x = prepared(shape, lists, 1, timeout_ns, [&](uint32_t card, uint32_t, uint32_t buffer) {
        return card == blocks[buffer].from ? const_cast<void*>(blocks[buffer].src) : blocks[buffer].dst;
      });
      constexpr uint32_t only[] = {0};
      x.walk(
          1, only,
          [&](uint32_t, uint32_t, uint32_t, At& at) {
            for (uint32_t i = 0; i < blocks.size(); ++i) {
              const Crossing c{0, i, {{blocks[i].from, blocks[i].to, {0, 1}, Kind::Finished}},
                               {{i, i, 0, 0, blocks[i].bytes}}, Dst::Free};
              at.send(c);
              at.arrive(c);
            }
            return false;
          },
          [](uint32_t) { return true; });
    }

   private:
    friend class At;
    static uint32_t per_chunk(const Shape& s) { return s.points * s.groups * 2 + 1; }
    uint32_t event(uint32_t chunk, const Crossing& c, bool sent, uint32_t card) const {
      if (c.point >= shape_.points || c.group >= shape_.groups)
        throw std::out_of_range("UbersMeerFiber::Exchange: a crossing outside the shape's points and groups");
      return (chunk * per_chunk(shape_) + (c.point * shape_.groups + c.group) * 2 + (sent ? 1 : 0)) * shape_.cards + card;
    }
    void* at(uint32_t card, uint32_t chunk, uint32_t buffer, size_t off) const {
      return reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(base_(card, chunk % shape_.lanes, buffer)) + off);
    }
    void send(uint32_t card, uint32_t chunk, const Crossing& c) {
      const auto sends = [&](uint32_t from) {
        return std::ranges::any_of(c.rows, [&](const Copy& e) { return e.from == from; });
      };
      const bool busy = c.dst == Dst::Busy;
      if (!sends(card) && !(busy && std::ranges::any_of(c.rows, [&](const Copy& e) { return e.to == card; })))
        return;   // no rows to send, and no sender waits for this card
      const uint32_t ready = event(chunk, c, false, card);
      lists_.signal(card, ready);
      if (!sends(card)) return;
      std::vector<uint32_t> waits{ready};
      std::vector<Lists::CopyRows> copies;
      for (uint32_t to = 0; busy && to < shape_.cards; ++to)
        if (to != card && std::ranges::any_of(c.rows, [&](const Copy& e) { return e.from == card && e.to == to; }))
          waits.push_back(event(chunk, c, false, to));
      for (const Copy& e : c.rows) {
        if (e.from != card) continue;
        for (const Piece& p : c.pieces) {
          // rows rounded up to a block: the block starts on a multiple and holds no other rows that cross to or
          // from the receiving card
          const Rows block{e.rows.first, (e.rows.count + p.pad - 1) / p.pad * p.pad};
          if (block.first % p.pad != 0 ||
              std::ranges::any_of(c.rows, [&](const Copy& o) {
                if (p.pad == 1) return false;
                return &o != &e && (o.to == e.to || o.from == e.to) && o.rows.first < block.end() &&
                       block.first < o.rows.end();
              }))
            throw std::invalid_argument("UbersMeerFiber::Exchange: a block of rows runs into another card's rows");
          const size_t sp = p.src_pitch ? p.src_pitch : p.row_bytes, dp = p.dst_pitch ? p.dst_pitch : p.row_bytes;
          const size_t landing = size_t(e.from < e.to ? e.from : e.from - 1) * p.dst_by_sender;
          copies.push_back({e.to, at(e.to, chunk, p.dst, p.dst_at + landing + size_t(e.rows.first) * dp),
                            at(card, chunk, p.src, p.src_at + size_t(e.rows.first) * sp), p.row_bytes, dp, sp,
                            block.count});
        }
      }
      const uint32_t sent = event(chunk, c, true, card);
      // who waits for it: the cards its rows land on, and the sender before it writes the rows again
      std::vector<uint32_t> waiters;
      for (uint32_t k = 1; k <= shape_.cards; ++k) {
        const uint32_t to = (card + k) % shape_.cards;
        if (to == card ? c.src != Src::Kept
                       : std::ranges::any_of(c.rows, [&](const Copy& e) { return e.from == card && e.to == to; }))
          waiters.push_back(to);
      }
      lists_.cross(card, waits, copies, sent, waiters);
      sent_[card].push_back({chunk, sent});
    }
    void arrive(uint32_t card, uint32_t chunk, const Crossing& c) {
      const bool kept = c.src == Src::Kept;   // its own copy: waited for at the chunk's end
      // the copies whose rows land on this card, and its own
      for (uint32_t from = 0; from < shape_.cards; ++from)
        if (std::ranges::any_of(c.rows, [&](const Copy& e) { return e.from == from && (from == card ? !kept : e.to == card); }))
          lists_.wait(card, event(chunk, c, true, from));
      if (!kept) std::erase(sent_[card], std::pair{chunk, event(chunk, c, true, card)});
    }
    // The chunk takes its lane: the chunk that had it has ended on every other card. On this card its own list,
    // which runs in order, holds that; one card records nothing.
    void begin(uint32_t card, uint32_t chunk) {
      for (uint32_t k = 0; chunk >= shape_.lanes && k < shape_.cards; ++k)
        if (k != card) lists_.wait_done(card, done_event(chunk - shape_.lanes, k));
    }
    // The chunk ends on this card: every row it sent has left, so its lane's buffers may be written again.
    void end(uint32_t card, uint32_t chunk) {
      if (shape_.cards == 1 && !shape_.host_ends) return;
      // The end's event, for whoever waits on it: the chunk of this walk that takes the lane next, or the host. It
      // follows the last copy the chunk sent and has not arrived at (rows it keeps, a tail's): its list runs in
      // order, so that one covers the ones before; on the copy's event, kept rows have no word. Where nobody waits
      // for the end nothing is recorded: the host waits for the lists before the lanes are used again.
      const auto last = std::ranges::find_last_if(sent_[card], [&](const auto& e) { return e.first == chunk; });
      const bool waited_for = shape_.host_ends || chunk + shape_.lanes < walk_chunks_;
      if (waited_for && !last.empty()) lists_.wait_done(card, last.front().second);
      std::erase_if(sent_[card], [&](const auto& e) { return e.first == chunk; });
      if (waited_for) lists_.signal_done(card, done_event(chunk, card));
    }

    [[noreturn]] static void stopped() {
      throw std::runtime_error("UbersMeerFiber::Exchange: the walk stopped (throw_in_walk)");
    }
    void stop_inside() {
      if (std::exchange(stop_inside_, false)) stopped();
    }

    WalkStop* stop_ = nullptr;
    bool stop_inside_ = false;
    uint32_t walk_chunks_ = 0;   // the chunks of the walk that records now
    Shape shape_;
    Lists& lists_;
    std::function<void*(uint32_t, uint32_t, uint32_t)> base_;
    // a card: (chunk, sent event) of the crossings it sent in and has not arrived at
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> sent_;
  };

  // ---- the mailbox: the exchange inside a decode list ------------------------------------------------------------

  // In a decode list nothing is recorded for a crossing: the sending card's kernel stores its part into the reading
  // card's memory, a landing, and the reader's kernel polls that landing a bounded number of rounds. The fiber owns
  // that memory for every model: for each kind of crossing (a box) a landing for every ordered pair of cards, a
  // card's counters and its own part, and a card's failure words. A card's engine binds the ends it is handed to
  // its kernels and learns nothing else about the other cards.

  // One kind of decode crossing of a model, as its kernels lay it out.
  struct Box {
    std::string_view name;      // "resid", "moe", "rotation": in errors
    uint32_t rows = 0;          // the rows the landing is laid out for; a list takes the box of its row count
    size_t landing_bytes = 0;   // one landing
    size_t counter_bytes = 0;   // one counter array; a card has a sender's and a reader's
    size_t own_bytes = 0;       // a card's own part kept beside the landings (the folded row); 0: none
  };
  static constexpr size_t kLandingAlign = 4096, kMailboxAlign = 64;
  static constexpr size_t mailbox_up(size_t v, size_t a) { return (v + a - 1) / a * a; }
  // The card memory one card's ends of the boxes take in a copy of `cards` cards (one card: none), and the words of
  // its failure record.
  static size_t mailbox_bytes(std::span<const Box> boxes, uint32_t cards) {
    if (cards <= 1) return 0;
    size_t n = 0;
    for (const Box& b : boxes)   // a box's landings start on a page
      n = mailbox_up(n, kLandingAlign) + (cards - 1) * mailbox_up(b.landing_bytes, kLandingAlign) +
          2 * mailbox_up(b.counter_bytes, kMailboxAlign) + mailbox_up(b.own_bytes, kMailboxAlign);
    return mailbox_up(n, kLandingAlign);
  }
  // The cards' memory of the boxes and its way to the host (mqb/fiber/ubers_meer_mailbox.h).
  class Mailbox;

 private:
  Rule rule_{};
  uint32_t cards_ = 1, rows_ = 0;
  std::vector<uint32_t> cuts_;
};

}  // namespace mqb::fiber
