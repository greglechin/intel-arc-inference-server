#include "mqb/speculation/kinds/dflash/drafter.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

#include "common/round_parts.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "mqb/blocks/control.h"
#include "mqb/mnemosyne/mqb_copier.h"
#include "mqb/speculation/dflash/dflash_control.h"
#include "mqb/speculation/dflash/dflash_rows.h"
#include "mqb/speculation/dflash/pair_scores.h"
#include "mqb/speculation/kinds/ring_aside.h"
#include "mqb/speculation/request_sets.h"

namespace mqb::speculation::dflash {
namespace {

using mqb::engine::Candidates;
using Readout = DFlashDraftOut;
using Ctl = DFlashCtl;
using blocks::Control;
using model::ListKey;

constexpr uint32_t kEdge = 8;   // a row block: the attention reads a block's rows from it
constexpr uint32_t kMostRows = 64, kMostBlocks = 16;
// The recordings kept of each use: more than two rounds run, so a list on the cards is never recorded over.
constexpr uint32_t kSetsKept = 64;

void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("speculation::dflash: " + what);
}
std::unique_ptr<l0::Mem> device(l0::Context& c, size_t bytes) {
  return std::make_unique<l0::Mem>(c, l0::MemKind::Device, bytes);
}
std::unique_ptr<l0::Mem> host(l0::Context& c, size_t bytes) {
  auto m = std::make_unique<l0::Mem>(c, l0::MemKind::Host, bytes);
  std::memset(m->ptr(), 0, bytes);
  return m;
}
void* off(const l0::Mem& m, size_t bytes) { return m.as<uint8_t>() + bytes; }

// The words of a list, a stride a list: the row table, the ids its rows embed, a lone list's two control blocks.
constexpr size_t kIdsAt = (kMostRows + 8 * kMostBlocks) * 4, kCtrlAt = kIdsAt + kMostRows * 4;
static_assert(kIdsAt >= 64 * 4, "DraftBind::ids has the table's words before it");
constexpr size_t kDctlAt = kCtrlAt + sizeof(Control);
constexpr size_t kWords = (kDctlAt + sizeof(Ctl) + 63) / 64 * 64;
// The candidates of a pass on the host, a stride a pass.
constexpr size_t kShare = size_t(kMostRows) * kWidth * 4;

// The words a list reads, from the host's copy, as the list's first commands.
void words_in(l0::CmdList& into, const l0::Mem& card, const l0::Mem& from, size_t base, bool lone, uint32_t rows,
              uint32_t blocks, bool ids) {
  const auto copy = [&](size_t at, size_t n) { into.copy(off(card, base + at), off(from, base + at), n); };
  if (!lone) copy(0, seqs_table_words(rows, blocks) * 4);
  if (ids) copy(kIdsAt, size_t(rows) * 4);
  if (lone) copy(kCtrlAt, sizeof(Control) + sizeof(Ctl));
}

RingShape ring_shape(const DFlashDesc& d, uint32_t heads) {
  return {.layers = uint32_t(d.layers), .window = uint32_t(d.max_window()), .row = size_t(heads) * d.head_dim * 2};
}
size_t ring_bytes(const DFlashDesc& d, uint32_t heads) { return ring_shape(d, heads).bytes(); }   // K, or V

// What a copy asks of the flow.
struct Copy {
  uint32_t requests = 1;
  uint32_t step_rows = 0;   // the most rows of taps one step leaves
  uint32_t tap_block = 0;   // TapRows::block
  Load::Aside aside{};
  // The follow lists of a turn: a request's own by request and piece, then the ones over several requests.
  uint32_t pieces() const { return (step_rows + kEdge - 1) / kEdge + 1; }
  uint32_t follows() const { return requests * pieces() + pieces() + requests; }
};
Copy copy_of(const Taps& taps, const Load& load) {
  return {taps.requests(), taps.most_step_rows(), taps.rows().block, load.aside};
}

// Which lists of one use are recorded: each over a set of requests, by what else it binds.
class Sets {
 public:
  using Key = std::array<uint64_t, 3>;
  explicit Sets(uint32_t requests) : sets_(requests, kSetsKept) {}
  RequestSets::Place place(const Key& key, std::span<const uint32_t> of, uint32_t blocks) {
    auto it = std::ranges::find(keys_, key);
    if (it == keys_.end()) it = keys_.insert(keys_.end(), key);
    return sets_.place(uint32_t(it - keys_.begin()), of, blocks);
  }
  std::span<const uint32_t> of(size_t at) const { return sets_.of(at); }
  uint32_t block(size_t at, uint32_t request) const { return sets_.block(at, request); }

 private:
  std::vector<Key> keys_;
  RequestSets sets_;
};

struct Recorded {
  bool made = false;
  std::optional<l0::CmdList> list{};
  Left left{};
  void drop() {
    made = false;
    list.reset();
    left = {};
  }
};

// A request's kept rows in a follow list: `rows` of them from the `skip`-th on, in the list's rows from `row` on.
struct Piece {
  uint32_t of = 0, skip = 0, rows = 0, row = 0;   // `of`: its entry among the keeps
};
// A follow list of a call: which of the lists, whose words, the tap row of its row 0. `ahead`: its rows lie projected.
struct Group {
  uint32_t list = 0, words = 0, row0 = 0;
  bool ahead = false;
  ListKey step{};
  std::vector<Piece> pieces{};
};

// The newest projection of a step's rows on a card (Values::projects): the first `rows` rows of step list `step`.
struct Ahead {
  ListKey step{};
  uint32_t rows = 0, turn = 0;   // turn 0: none
};

class BlockDrafter;

class BlockPart final : public Part {
 public:
  BlockPart(BlockDrafter& d, l0::Context& ctx, Taps& taps, std::unique_ptr<Recorder> rec, uint32_t card);

  size_t bytes() const override;
  void reset(Request r, l0::CmdList& now) override;
  void state_pieces(Request r, uint32_t pos, size_t at, bool load, bool snapshot,
                    std::vector<mnemosyne::CopyPiece>& out) override;
  l0::CmdList* list(const Pass& pass, uint32_t stage) override;
  Candidates found(const Pass& pass, uint32_t stage) override;
  void follow(std::span<const KeptRows> most, uint32_t turn, std::vector<l0::CmdList*>& out) override;
  void behind(const ListKey& list, uint32_t rows, std::vector<l0::CmdList*>& out) override;
  void record_prompt(const PromptTaps& taps, l0::CmdList& into, void* scratch, size_t scratch_bytes) override;
  void overwrites(const PromptTaps& taps, std::vector<Bytes>& out) override;
  void points_over() override {
    if (aside_) aside_->over();
  }

 private:
  friend class BlockDrafter;
  struct RingMem {
    std::unique_ptr<l0::Mem> k, v;
  };
  Recorded& recorded(size_t entry, uint32_t stage, const DraftList& l, uint32_t place);
  std::vector<Ring> rings(std::span<const uint32_t> of, uint32_t blocks) const;

  BlockDrafter& d_;
  l0::Context& ctx_;
  Taps& taps_;
  std::unique_ptr<Recorder> rec_;
  const uint32_t card_;
  const Heads heads_;
  std::vector<RingMem> rings_;   // by request
  std::optional<RingAside> aside_;   // on a card with rings
  // Draft lists: their words by place; the readbacks and the Controls of the walks by request; what a pass leaves for
  // the host by place.
  std::unique_ptr<l0::Mem> words_, words_host_, out_, out_host_, walked_, cand_, unary_, base_;
  std::vector<std::unique_ptr<l0::Mem>> hid_;
  std::vector<uint32_t> ids_;                   // a pass's walked ids, row after row, for the cards' check
  std::vector<std::vector<Recorded>> drafts_;   // by stage, by the set's entry
  // Follow lists: their words by turn and list.
  std::unique_ptr<l0::Mem> kept_, kept_host_;
  std::vector<Recorded> follows_;
  // The projections behind a step: their recordings by taps, first row, rows and turn. The next step's go to the other
  // turn: that step's fence covers the lists of this one, so a list is never submitted again while it runs.
  std::map<std::tuple<const void*, uint32_t, uint32_t, uint32_t>, l0::CmdList> projects_;
  uint32_t project_turn_ = 2;
  Ahead ahead_{};
};

class BlockDrafter final : public Drafter {
 public:
  BlockDrafter(std::span<l0::Context* const> ctx, std::span<Taps* const> taps,
               std::vector<std::unique_ptr<Recorder>> cards, const Load& load);

  const Facts& facts() const override { return facts_; }
  Part& part(uint32_t card) override { return *parts_.at(card); }
  void fill(const Pass& pass, bool none) override;
  bool joined(const Pass& pass, uint32_t stage) override;
  Readback readback(Request r) override;
  void scores_after(Request r, uint32_t j, uint32_t sender, float* out) override;
  void follow(std::span<const KeptRows> most, std::span<const KeptRows> kept, uint32_t turn) override;

 private:
  friend class BlockPart;
  struct At {   // a pass's list: its recording, and the place of its words
    size_t entry = 0;
    uint32_t place = 0;
  };
  // A request's last draft: its readback, and where what scores it after any sender lies until it is summed.
  struct Drafted {
    const Readout* out = nullptr;
    const float* image = nullptr;   // the pass's projection [slices][list_rows][rank]; null: none
    uint32_t place = 0, row0 = 0, list_rows = 0, slices = 1;
    uint64_t written = 0;           // the place's passes when it was drafted
    std::vector<float> hid{};       // [the block's rows][rank], summed at its first use
    std::vector<uint32_t> ids{}, chosen{}, cand{};
    std::vector<float> scores{};
  };

  At at(const Pass& pass);
  uint32_t rows_of(const Block& b, const DraftList& l) const { return v_.whole_block ? l.deepest : b.depth + 1; }
  bool walks() const { return v_.shares && v_.stages == 1; }
  void codebooks(std::span<l0::Context* const> ctx);
  void record_first();
  PairView pairs(Drafted& x);
  std::vector<Group> groups(std::span<const KeptRows> most, const Ahead& ahead) const;
  size_t follow_at(const Group& g, std::span<const KeptRows> most, uint32_t turn, const Ahead& ahead);
  const BlockPart& holder() const {   // the first card with a ring
    return **std::ranges::find_if(parts_, [](const auto& p) { return p->heads_.heads != 0; });
  }

  const Values v_;
  const Copy copy_;
  const std::vector<DraftList> lists_;       // Facts::passes' lists, in its order
  const uint32_t own_places_, places_;       // the lone lists' places (one a request), then the others'
  Facts facts_;
  Sets draft_sets_, follow_sets_;
  std::vector<std::unique_ptr<BlockPart>> parts_;
  Ahead gate_{};                             // the projection the follow lists behind the gate were named with
  std::vector<uint64_t> written_;            // the passes a place's words were written for
  std::vector<Drafted> drafted_;
  std::unique_ptr<l0::Mem> host_out_;        // the readbacks the host's own walk writes
  std::vector<uint16_t> pred_, succ_;        // the codebooks, where the host scores
};

// ---- a card's part -------------------------------------------------------------------------------------------------

BlockPart::BlockPart(BlockDrafter& d, l0::Context& ctx, Taps& taps, std::unique_ptr<Recorder> rec, uint32_t card)
    : d_(d), ctx_(ctx), taps_(taps), rec_(std::move(rec)), card_(card), heads_(rec_->heads()) {
  const Copy& c = d.copy_;
  l0::CmdList now = l0::CmdList::immediate(ctx);
  if (heads_.heads != 0) {
    const size_t n = ring_bytes(d.v_.desc, heads_.heads);
    for (uint32_t r = 0; r < c.requests; ++r) {
      rings_.push_back({device(ctx, n), device(ctx, n)});
      reset(r, now);
    }
    aside_.emplace(ctx, ring_shape(d.v_.desc, heads_.heads), c.aside);
    kept_ = device(ctx, 2 * c.follows() * kWords);
    kept_host_ = host(ctx, 2 * c.follows() * kWords);
  }
  words_ = device(ctx, d.places_ * kWords);
  words_host_ = host(ctx, d.places_ * kWords);
  out_ = device(ctx, c.requests * sizeof(Readout));
  out_host_ = host(ctx, c.requests * sizeof(Readout));
  walked_ = device(ctx, c.requests * sizeof(Control));
  // Idle blocks leave a readback as it was, and several cards' are held against each other.
  now.fill(out_->ptr(), 0u, out_->size());
  if (d.v_.shares)
    for (auto* m : {&cand_, &unary_, &base_}) *m = host(ctx, d.places_ * kShare);
  hid_.resize(d.places_);
  drafts_.resize(d.v_.stages);
  for (auto& s : drafts_) s.resize(kSetsKept);
  follows_.resize(kSetsKept);
}

size_t BlockPart::bytes() const {
  size_t n = rec_->bytes();
  for (const RingMem& m : rings_) n += m.k->size() + m.v->size();
  if (aside_) n += aside_->bytes();
  for (const auto* m : {&words_, &out_, &walked_, &kept_})
    if (*m) n += (*m)->size();
  return n;
}

void BlockPart::reset(Request r, l0::CmdList& now) {
  if (heads_.heads == 0) return;
  const RingMem& m = rings_.at(r);
  if (aside_) aside_->forget(r);
  now.fill(m.k->ptr(), 0u, m.k->size());
  now.fill(m.v->ptr(), 0u, m.v->size());
}

// The image of a chat holds K, then V, each [layers][window][every kv head][head dim]: a card's heads are a strided
// run of each, or all of it. Heads that several cards hold are saved by the first of them.
void BlockPart::state_pieces(Request r, uint32_t pos, size_t to, bool load, bool snapshot,
                             std::vector<mnemosyne::CopyPiece>& out) {
  if (heads_.heads == 0) return;
  for (uint32_t c = 0; !load && c < card_; ++c)
    if (const Heads& h = d_.parts_[c]->heads_; h.heads != 0 && h.first == heads_.first) return;
  const RingMem& m = rings_.at(r);
  const DFlashDesc& d = d_.v_.desc;
  const size_t head = size_t(d.head_dim) * 2, run = heads_.heads * head, row = d.kv_heads * head;
  const auto piece = [&](const RingAside::Run& x, size_t end) {
    mnemosyne::CopyPiece p{.card = card_, .dev = x.dev, .at = to + heads_.first * head + x.first * row,
                         .row_bytes = run == row ? x.rows * run : run, .dev_end = end, .rewritten = x.live};
    if (run != row) {
      p.count = x.rows;
      p.host_pitch = row;
    }
    out.push_back(p);
  };
  const auto rows = uint32_t(d.layers * d.max_window());
  RingAside::Saved saved;
  if (snapshot) saved = aside_->saving(r, pos, {m.k->ptr(), m.v->ptr()});
  for (const bool v : {false, true}) {
    const l0::Mem& ring = v ? *m.v : *m.k;
    if (!snapshot) piece({.dev = ring.as<uint8_t>(), .rows = rows}, ring.size());
    for (const RingAside::Run& x : v ? saved.v : saved.k)
      piece(x, x.live ? (x.first + size_t(x.rows)) * run : x.offset + x.rows * run);
    to += ring_bytes(d, d.kv_heads);
  }
}

// A block past the set's requests is bound to the first one's ring; no row of it is ever live.
std::vector<Ring> BlockPart::rings(std::span<const uint32_t> of, uint32_t blocks) const {
  std::vector<Ring> v;
  for (uint32_t z = 0; heads_.heads != 0 && z < blocks; ++z) {
    const RingMem& m = rings_.at(of[z < of.size() ? z : 0]);
    v.push_back({m.k->ptr(), m.v->ptr()});
  }
  return v;
}

Recorded& BlockPart::recorded(size_t entry, uint32_t stage, const DraftList& l, uint32_t place) {
  Recorded& r = drafts_.at(stage).at(entry);
  if (r.made) return r;
  const std::span<const uint32_t> of = d_.draft_sets_.of(entry);
  const size_t base = place * kWords, share = place * kShare, cand_bytes = size_t(l.rows - 1) * kWidth * 4;
  common::round_count(common::RoundCount::Lists);
  l0::CmdList into = l0::CmdList::regular(ctx_);
  if (stage == 0) {
    words_in(into, *words_, *words_host_, base, l.lone, l.rows, l.blocks, true);
  } else if (const Left first = recorded(entry, 0, l, place).left; first.cand) {   // the joined ones back
    into.copy(first.cand, off(*cand_, share), cand_bytes);
    into.copy(first.unary, off(*unary_, share), cand_bytes);
    if (first.base) into.copy(first.base, off(*base_, share), cand_bytes);
  }
  const std::vector<Ring> ring = rings(of, l.blocks);
  std::vector<void*> out, walked;
  for (uint32_t z = 0; z < l.blocks; ++z) {
    const uint32_t q = of[z < of.size() ? z : 0];
    out.push_back(off(*out_, q * sizeof(Readout)));
    walked.push_back(off(*walked_, q * sizeof(Control)));
  }
  const Left left = rec_->draft({.list = l,
                                 .index = place,
                                 .table = off(*words_, base),
                                 .ids = off(*words_, base + kIdsAt),
                                 .ctrl = off(*words_, base + kCtrlAt),
                                 .dctl = off(*words_, base + kDctlAt),
                                 .rings = ring,
                                 .out = out,
                                 .walked = walked},
                                stage, into);
  if (left.any) {
    if (left.walked)
      for (uint32_t z = 0; z < std::min<size_t>(l.blocks, of.size()); ++z)
        into.copy(off(*out_host_, of[z] * sizeof(Readout)), out[z],
                  l.deepest > kEdge ? sizeof(Readout) : kDraftOutRows8);
    if (left.cand && stage == 0) {
      if (!cand_) throw std::logic_error("speculation::dflash: a share of the candidates, and Values::shares is false");
      into.copy(off(*cand_, share), left.cand, cand_bytes);
      into.copy(off(*unary_, share), left.unary, cand_bytes);
      if (left.base) into.copy(off(*base_, share), left.base, cand_bytes);
    }
    if (left.hid) {
      const size_t row = size_t(d_.v_.desc.sel_rank) * 4 * left.slices;
      if (!hid_.at(place)) hid_[place] = host(ctx_, kMostRows * row);
      into.copy(hid_[place]->ptr(), left.hid, l.rows * row);
    }
    into.close();
    r.list.emplace(std::move(into));
  }
  r.left = left;
  r.made = true;
  return r;
}

l0::CmdList* BlockPart::list(const Pass& pass, uint32_t stage) {
  const BlockDrafter::At a = d_.at(pass);
  Recorded& r = recorded(a.entry, stage, d_.lists_[pass.list], a.place);
  return r.list ? &*r.list : nullptr;
}

// A share of the candidates, up to the last block's last draft row; or, where several cards walked, the ids each of
// them wrote, for the conductor to hold against one another.
Candidates BlockPart::found(const Pass& pass, uint32_t stage) {
  const BlockDrafter::At a = d_.at(pass);
  const DraftList& l = d_.lists_[pass.list];
  Candidates c;
  if (d_.v_.shares && stage == 0) {
    for (const Block& b : pass.blocks) c.rows = std::max(c.rows, b.row0 + d_.rows_of(b, l) - 1);
    c.width = kWidth;
    c.ids = static_cast<uint32_t*>(off(*cand_, a.place * kShare));
    c.values = static_cast<uint32_t*>(off(*unary_, a.place * kShare));
    if (recorded(a.entry, 0, l, a.place).left.base) c.with = static_cast<uint32_t*>(off(*base_, a.place * kShare));
    c.real = d_.v_.desc.vocab;
    return c;
  }
  const auto walked = [&](const std::unique_ptr<BlockPart>& p) {
    return p->recorded(a.entry, stage, l, a.place).left.walked;
  };
  if (std::ranges::count_if(d_.parts_, walked) < 2) return {};
  if (pass.index == 0) ids_.clear();
  ids_.reserve(size_t(d_.copy_.requests) * kMostRows);   // the passes before this one keep their place
  const size_t from = ids_.size();
  for (const Block& b : pass.blocks) {
    const Readout& o = out_host_->as<Readout>()[b.request];
    for (uint32_t j = 0; j + 1 < d_.rows_of(b, l); ++j) ids_.push_back(o.id(j));
  }
  c.rows = uint32_t(ids_.size() - from);
  c.ids = ids_.data() + from;
  c.takes = !walked(d_.parts_[card_]);
  return c;
}

void BlockPart::follow(std::span<const KeptRows> most, uint32_t turn, std::vector<l0::CmdList*>& out) {
  if (heads_.heads == 0) return;
  if (turn == 1) d_.gate_ = ahead_;   // their tables are written once the next step may be on its way
  for (const Group& g : d_.groups(most, ahead_)) {
    const size_t entry = d_.follow_at(g, most, turn, ahead_);
    const FollowList& l = d_.v_.follows[g.list];
    Recorded& r = follows_.at(entry);
    if (!r.made) {
      const void* taps = taps_.step_taps(g.step);
      require(taps != nullptr, "rows are kept of a step whose list leaves no taps");
      const size_t base = (size_t(turn) * d_.copy_.follows() + g.words) * kWords;
      const std::vector<Ring> ring = rings(d_.follow_sets_.of(entry), l.blocks);
      common::round_count(common::RoundCount::Lists);
      l0::CmdList into = l0::CmdList::regular(ctx_);
      words_in(into, *kept_, *kept_host_, base, l.lone, l.table(), l.blocks, false);
      rec_->follow({.list = l,
                    .taps = taps,
                    .row0 = g.row0,
                    .projected = g.ahead ? ahead_.turn : 0,
                    .table = off(*kept_, base),
                    .dctl = off(*kept_, base + kDctlAt),
                    .rings = ring},
                   into);
      into.close();
      r.list.emplace(std::move(into));
      r.made = true;
    }
    out.push_back(&*r.list);
  }
}

void BlockPart::behind(const ListKey& list, uint32_t rows, std::vector<l0::CmdList*>& out) {
  if (heads_.heads == 0 || d_.v_.projects.empty()) return;
  ahead_ = {};
  const void* const taps = taps_.step_taps(list);
  if (!taps) return;
  project_turn_ ^= 3;
  const std::vector<uint32_t>& lists = d_.v_.projects;
  for (uint32_t row0 = 0; row0 < rows; row0 += lists.back()) {
    const auto wide = std::ranges::lower_bound(lists, std::min(rows - row0, lists.back()));
    const std::tuple key{taps, row0, *wide, project_turn_};
    auto at = projects_.find(key);
    if (at == projects_.end()) {
      common::round_count(common::RoundCount::Lists);
      l0::CmdList into = l0::CmdList::regular(ctx_);
      rec_->project({.taps = taps, .row0 = row0, .rows = *wide, .turn = project_turn_}, into);
      into.close();
      at = projects_.emplace(key, std::move(into)).first;
    }
    out.push_back(&at->second);
  }
  ahead_ = {list, rows, project_turn_};
}

void BlockPart::overwrites(const PromptTaps& taps, std::vector<Bytes>& out) {
  if (heads_.heads == 0) return;
  const auto add = [&](const RingMem& m) {
    out.push_back({m.k->ptr(), m.k->size()});
    out.push_back({m.v->ptr(), m.v->size()});
  };
  if (taps.n == 0) return;
  add(rings_.at(taps.request));
  aside_->writes(taps.request, taps.pos, taps.n, out);
}

void BlockPart::record_prompt(const PromptTaps& taps, l0::CmdList& into, void* scratch, size_t scratch_bytes) {
  if (heads_.heads == 0) return;
  const RingMem& m = rings_.at(taps.request);
  if (taps.n > d_.facts_.window)
    throw std::logic_error("speculation::dflash: " + std::to_string(taps.n) + " prompt rows for a window of " +
                           std::to_string(d_.facts_.window));
  if (taps.n != 0) {
    aside_->before(taps.request, taps.pos, taps.n, {m.k->ptr(), m.v->ptr()}, into);
    rec_->prompt({taps.rows, taps.pos, taps.n, {m.k->ptr(), m.v->ptr()}, scratch, scratch_bytes}, into);
  }
  if (taps.snap) aside_->point(taps.request, taps.pos + taps.n);
}

// ---- the copy's drafter --------------------------------------------------------------------------------------------

// The lists as a pass is placed on them: one that holds no more requests than the list before it at the same rows is
// left out.
std::vector<DraftList> pass_lists(std::span<const DraftList> all, uint32_t requests) {
  std::vector<DraftList> v;
  for (DraftList l : all) {
    if (l.rows > kMostRows || l.blocks > kMostBlocks || l.holds > l.blocks || l.lone != (l.blocks == 1))
      throw std::logic_error("speculation::dflash: a draft list of " + std::to_string(l.rows) + " rows over " +
                             std::to_string(l.blocks) + " requests");
    l.holds = std::min(l.holds, requests);
    if (v.empty() || v.back().rows != l.rows || v.back().holds < l.holds) v.push_back(l);
  }
  require(!v.empty(), "the build holds no lists of this drafter's kernels");
  return v;
}

BlockDrafter::BlockDrafter(std::span<l0::Context* const> ctx, std::span<Taps* const> taps,
                           std::vector<std::unique_ptr<Recorder>> cards, const Load& load)
    : v_(cards.at(0)->values()),
      copy_(copy_of(*taps[0], load)),
      lists_(pass_lists(v_.drafts, copy_.requests)),
      own_places_(std::ranges::any_of(lists_, &DraftList::lone) ? copy_.requests : 0),
      places_(places(lists_, copy_.requests)),
      draft_sets_(copy_.requests),
      follow_sets_(copy_.requests),
      written_(places_),
      drafted_(copy_.requests) {
  const DFlashDesc& d = v_.desc;
  require(d.all_sliding(), "a layer without a window: a ring holds a window's positions");
  require(!v_.follows.empty(), "the build holds no lists that take kept rows");
  require(std::ranges::all_of(v_.drafts, [&](const DraftList& l) { return l.rows <= v_.rows; }) &&
              std::ranges::all_of(v_.follows, [&](const FollowList& l) { return l.rows <= v_.rows; }) &&
              std::ranges::all_of(v_.projects, [&](uint32_t rows) { return rows <= v_.rows; }),
          "a list is wider than the " + std::to_string(v_.rows) + " rows its scratch holds");
  const uint32_t deepest = std::ranges::max_element(lists_, {}, &DraftList::deepest)->deepest;
  facts_.name = v_.name;
  facts_.most = std::min(d.max_k(), deepest - 1);
  if (load.most != 0) facts_.most = std::min(facts_.most, load.most);
  facts_.whole_block = v_.whole_block;
  facts_.width = kWidth;
  facts_.logits = v_.scored_all;   // such a readback's scores over the row's rms are the logits its walk draws from
  facts_.pairs = v_.pairs;
  facts_.samples = true;
  facts_.window = d.max_window();
  facts_.passes = {kEdge, deepest, {}};
  for (const DraftList& l : lists_) facts_.passes.lists.push_back({l.rows, 0, copy_.requests, l.holds, l.deepest});
  facts_.stages = v_.stages;
  facts_.together = v_.together;
  facts_.held_passes = v_.together ? places_ : 1;
  facts_.follows.lists = true;
  facts_.follows.rows = copy_.step_rows;
  facts_.follows.every_row = !v_.projects.empty();
  if (!v_.projects.empty()) {
    const FollowList& widest = v_.follows.back();
    const uint32_t stride = widest.stride, most = v_.projects.back();
    require(widest.rows >= stride && std::ranges::all_of(v_.follows, [&](const FollowList& l) {
              return l.lone || (!widest.lone && l.blocks <= widest.blocks);
            }),
            "the widest follow list does not take every row and request that lies in a projection");
    require(stride != 0 && stride % most == 0 && copy_.tap_block % most == 0,
            "a list that projects a step's rows crosses the edge of what a follow list reads");
  }
  facts_.key = v_.key;
  facts_.chat_bytes = 2 * ring_bytes(d, d.kv_heads);
  for (uint32_t c = 0; c < cards.size(); ++c)
    parts_.push_back(std::make_unique<BlockPart>(*this, *ctx[c], *taps[c], std::move(cards[c]), c));
  if (walks()) host_out_ = host(*ctx[0], copy_.requests * sizeof(Readout));
  if (walks() || (v_.pairs && !v_.scored_all)) codebooks(ctx);
  record_first();
}

// The codebooks to the host, once.
void BlockDrafter::codebooks(std::span<l0::Context* const> ctx) {
  const size_t n = size_t(v_.desc.vocab) * v_.desc.sel_rank;
  require(v_.desc.sel_rank <= PairView::kMaxRank, "a selector's rank past the host's scores");
  for (uint32_t c = 0; c < parts_.size(); ++c) {
    const Codebooks b = parts_[c]->rec_->codebooks();
    if (!b.pred || !b.succ) continue;
    pred_.resize(n);
    succ_.resize(n);
    l0::CmdList now = l0::CmdList::immediate(*ctx[c]);
    now.copy(pred_.data(), b.pred, n * 2);
    now.copy(succ_.data(), b.succ, n * 2);
    return;
  }
  throw std::logic_error("speculation::dflash: the host scores the drafts and no card gives the codebooks");
}

// The lists over the lowest requests, so that the first rounds find them recorded.
void BlockDrafter::record_first() {
  for (uint32_t l = 0; l < lists_.size(); ++l) {
    std::vector<Block> blocks;
    for (uint32_t r = 0; r < lists_[l].holds; ++r) blocks.push_back({.request = r, .depth = 1});
    for (auto& c : parts_)
      for (uint32_t s = 0; s < v_.stages; ++s) c->list({l, 0, blocks}, s);
  }
}

BlockDrafter::At BlockDrafter::at(const Pass& pass) {
  const DraftList& l = lists_.at(pass.list);
  std::vector<uint32_t> of;
  for (const Block& b : pass.blocks) of.push_back(b.request);
  const uint32_t place = l.lone ? of.at(0) : own_places_ + pass.index;
  if (place >= places_) throw std::logic_error("speculation::dflash: a round of more passes than its lists have places");
  const RequestSets::Place p = draft_sets_.place({pass.list, place}, of, l.blocks);
  if (p.record)
    for (auto& c : parts_)
      for (auto& s : c->drafts_) s.at(p.at).drop();
  return {p.at, place};
}

void BlockDrafter::fill(const Pass& pass, bool none) {
  const DraftList& l = lists_.at(pass.list);
  const At a = at(pass);
  std::vector<SeqsBlock> blocks;
  for (const Block& b : pass.blocks) {
    if (none) break;
    if (!(b.temperature >= 0.0f)) throw std::invalid_argument("speculation::dflash: a temperature below 0");
    const uint32_t rows = rows_of(b, l);
    blocks.push_back({draft_sets_.block(a.entry, b.request), b.row0, rows, b.pos, rows - 1, b.anchor, b.temperature,
                      uint32_t(b.seed), uint32_t(b.seed >> 32)});
  }
  Control ctrl{};
  Ctl dctl{};
  if (l.lone && !blocks.empty()) {
    const SeqsBlock& b = blocks[0];
    ctrl.pos = b.pos;
    ctrl.cur_token[0] = ctrl.wide_cur[0] = b.anchor;
    dctl.k = b.k;
    dctl.temperature = b.temperature;
    dctl.seed_lo = b.seed_lo;
    dctl.seed_hi = b.seed_hi;
  }
  ++written_[a.place];
  for (auto& c : parts_) {
    auto* const w = static_cast<uint8_t*>(off(*c->words_host_, a.place * kWords));
    if (l.lone) {
      std::memcpy(w + kCtrlAt, &ctrl, sizeof ctrl);
      std::memcpy(w + kDctlAt, &dctl, sizeof dctl);
    } else {
      fill_seqs_table(reinterpret_cast<uint32_t*>(w), l.rows, l.blocks, blocks);
    }
    auto* const ids = reinterpret_cast<uint32_t*>(w + kIdsAt);
    std::fill_n(ids, l.rows, v_.desc.mask_id);
    for (const SeqsBlock& b : blocks) ids[b.row0] = b.anchor;
  }
}

bool BlockDrafter::joined(const Pass& pass, uint32_t stage) {
  if (stage + 1 < v_.stages) return false;
  const DraftList& l = lists_.at(pass.list);
  const At a = at(pass);
  const BlockPart* reader = nullptr;   // the first card that walked
  const float* image = nullptr;
  uint32_t slices = 1;
  for (auto& c : parts_) {
    if (!reader && c->recorded(a.entry, stage, l, a.place).left.walked) reader = c.get();
    if (const Left& f = c->recorded(a.entry, 0, l, a.place).left; !image && f.hid) {
      image = c->hid_[a.place]->as<float>();
      slices = f.slices;
    }
  }
  if (!walks() && !reader) throw std::logic_error("speculation::dflash: no card walked the pass");
  for (const Block& b : pass.blocks) {
    Drafted& x = drafted_.at(b.request);
    x = {.image = image, .place = a.place, .row0 = b.row0, .list_rows = l.rows, .slices = slices,
         .written = written_[a.place]};
    const uint32_t k = rows_of(b, l) - 1;
    if (walks()) {   // the block's draft j is head row row0 + j of the joined candidates
      const size_t at = size_t(b.row0) * kWidth;
      const BlockPart& p = *parts_[0];
      Readout& o = host_out_->as<Readout>()[b.request];
      walk_rows(pairs(x), static_cast<const uint32_t*>(off(*p.cand_, a.place * kShare)) + at,
                                 static_cast<const float*>(off(*p.unary_, a.place * kShare)) + at, k, b.pos, b.anchor,
                                 b.temperature, b.seed, o);
      x.out = &o;
    } else {
      x.out = reader->out_host_->as<Readout>() + b.request;
    }
    if (!v_.together && !l.lone && image) (void)pairs(x);   // the round's next pass takes the same place
    require(x.out->k == k, "request " + std::to_string(b.request) + " was drafted " + std::to_string(x.out->k) +
                               " ids, not " + std::to_string(k));
  }
  return true;
}

PairView BlockDrafter::pairs(Drafted& x) {
  const uint32_t rank = v_.desc.sel_rank;
  if (x.hid.empty()) {
    if (!x.image || pred_.empty() || x.written != written_[x.place])
      throw std::logic_error("speculation::dflash: nothing scores this draft after another sender any more");
    const uint32_t n = std::min(x.list_rows - x.row0, 2 * kEdge);
    x.hid.assign(size_t(n) * rank, 0.0f);
    for (uint32_t s = 0; s < x.slices; ++s) {
      const float* from = x.image + (size_t(s) * x.list_rows + x.row0) * rank;
      for (size_t i = 0; i < x.hid.size(); ++i) x.hid[i] += from[i];
    }
  }
  return {pred_.data(), succ_.data(), x.hid.data(), v_.desc.vocab, rank, v_.cap};
}

// The drafts in one run of rows each, whatever the block's depth; the scores in units of a logit.
Readback BlockDrafter::readback(Request r) {
  Drafted& x = drafted_.at(r);
  if (!x.out) return {};
  const Readout& o = *x.out;
  if (x.ids.empty())
    for (uint32_t j = 0; j < o.k; ++j) {
      const float unit = v_.scored_all ? o.pair_rms[j] : 1.0f;
      x.ids.push_back(o.id(j));
      x.chosen.push_back(o.chosen_at(j));
      x.cand.insert(x.cand.end(), o.cand_row(j), o.cand_row(j) + kWidth);
      for (uint32_t c = 0; c < kWidth; ++c) x.scores.push_back(o.scores_row(j)[c] / unit);
    }
  return {o.k, o.pos, o.anchor, x.ids, x.chosen, x.cand.data(), x.scores.data(), 1.0f};
}

void BlockDrafter::scores_after(Request r, uint32_t j, uint32_t sender, float* out) {
  Drafted& x = drafted_.at(r);
  if (!x.out || j >= x.out->k) throw std::logic_error("speculation::dflash: a row the last draft does not have");
  const Readout& o = *x.out;
  if (!v_.scored_all) return pair_row(pairs(x), o, j, sender, out);
  uint32_t s = 0;   // the sender among the candidates of the row before; row 0 has the anchor's scores in each
  if (j > 0) s = uint32_t(std::find(o.cand_row(j - 1), o.cand_row(j - 1) + kWidth, sender) - o.cand_row(j - 1));
  if (s == kWidth) throw std::logic_error("speculation::dflash: a sender that is no candidate of the row before");
  for (uint32_t c = 0; c < kWidth; ++c) out[c] = o.pair[j][s][c] / o.pair_rms[j];
}

// ---- kept rows -----------------------------------------------------------------------------------------------------

// The follow lists for the keeps, the same for the same `most`: the step's tap rows in windows of the widest list,
// each window's requests on the narrowest list that reaches their last row, one request alone on its own list where
// that holds its rows. Without lists over several requests every request's rows go through its own. Rows that lie
// projected as a chain (not those the model's Keep list moves) go to the lists that read a projection.
std::vector<Group> BlockDrafter::groups(std::span<const KeptRows> most, const Ahead& last) const {
  const std::vector<FollowList>& all = v_.follows;
  const uint32_t stride = v_.projects.empty() ? 0 : all.back().stride;
  const auto lies_ahead = [&](const KeptRows& k) {
    return last.turn != 0 && !k.moved && k.list == last.step && k.row0 + k.n <= last.rows;
  };
  const auto reads = [&](const FollowList& l, bool ahead) { return !ahead || l.stride == stride; };
  uint32_t lone = uint32_t(all.size()), wide = 0, blocks = 0;
  for (uint32_t l = 0; l < all.size(); ++l) {
    if (all[l].lone) lone = l;
    else wide = std::max(wide, all[l].rows), blocks = std::max(blocks, all[l].blocks);
  }
  const uint32_t pieces = copy_.pieces();
  std::vector<uint32_t> own(copy_.requests, 0);
  uint32_t several = 0;
  std::vector<Group> out;
  const auto end = [&](uint32_t row, uint32_t rows) {   // of the rows from `row` on that lie together in the taps
    return copy_.tap_block ? std::min(row + rows, (row / copy_.tap_block + 1) * copy_.tap_block) : row + rows;
  };
  const auto alone = [&](uint32_t e, uint32_t skip, uint32_t rows, bool ahead) {
    const KeptRows& k = most[e];
    const uint32_t n = own.at(k.request)++;
    if (n >= pieces) throw std::logic_error("speculation::dflash: more kept rows than a step leaves");
    out.push_back({lone, k.request * pieces + n, k.row0 + skip, ahead, k.list, {{e, skip, rows, 0}}});
  };
  if (wide == 0) {
    for (uint32_t e = 0; e < most.size(); ++e)
      for (uint32_t skip = 0, n = 0; skip < most[e].n; skip += n) {
        const uint32_t row = most[e].row0 + skip;
        const bool ahead = lies_ahead(most[e]);
        n = end(row, std::min(all[lone].rows, most[e].n - skip)) - row;
        if (ahead) n = std::min(n, stride - row % stride);
        alone(e, skip, n, ahead);
      }
    return out;
  }
  std::vector<Group> windows;   // Group::row0 the window's first tap row
  for (uint32_t e = 0; e < most.size(); ++e) {
    const KeptRows& k = most[e];
    const bool ahead = lies_ahead(k);
    const uint32_t window = ahead ? stride : wide;
    for (uint32_t skip = 0, n = 0; skip < k.n; skip += n) {
      const uint32_t row = k.row0 + skip, first = row / window * window;
      n = std::min(k.n - skip, first + window - row);
      auto g = std::ranges::find_if(windows, [&](const Group& w) {
        return w.step == k.list && w.row0 == first && w.ahead == ahead && w.pieces.size() < blocks &&
               std::ranges::none_of(w.pieces, [&](const Piece& p) { return most[p.of].request == k.request; });
      });
      if (g == windows.end()) g = windows.insert(windows.end(), Group{.row0 = first, .ahead = ahead, .step = k.list});
      g->pieces.push_back({e, skip, n, row - first});
    }
  }
  for (Group& g : windows) {
    const Piece& p = g.pieces[0];
    if (g.pieces.size() == 1 && lone < all.size() && reads(all[lone], g.ahead) && p.rows <= all[lone].rows &&
        end(g.row0 + p.row, p.rows) == g.row0 + p.row + p.rows) {
      alone(p.of, p.skip, p.rows, g.ahead);
      continue;
    }
    uint32_t reach = 0;
    for (const Piece& x : g.pieces) reach = std::max(reach, x.row + x.rows);
    g.list = uint32_t(std::ranges::find_if(all, [&](const FollowList& l) {
                        return !l.lone && reads(l, g.ahead) && l.rows >= reach && l.blocks >= g.pieces.size();
                      }) - all.begin());
    g.words = copy_.requests * pieces + several++;
    if (g.list == all.size() || g.words >= copy_.follows())
      throw std::logic_error("speculation::dflash: kept rows that no follow list takes");
    out.push_back(std::move(g));
  }
  return out;
}

size_t BlockDrafter::follow_at(const Group& g, std::span<const KeptRows> most, uint32_t turn, const Ahead& last) {
  std::vector<uint32_t> of;
  for (const Piece& p : g.pieces) of.push_back(most[p.of].request);
  const void* taps = holder().taps_.step_taps(g.step);   // step lists that share their taps share the recording
  const uint64_t projected = g.ahead ? last.turn : 0;
  const RequestSets::Place p = follow_sets_.place(
      {projected << 48 | uint64_t(g.list) << 40 | uint64_t(turn) << 32 | g.words, g.row0, reinterpret_cast<uintptr_t>(taps)}, of,
      v_.follows[g.list].blocks);
  if (p.record)
    for (auto& c : parts_) c->follows_.at(p.at).drop();
  return p.at;
}

void BlockDrafter::follow(std::span<const KeptRows> most, std::span<const KeptRows> kept, uint32_t turn) {
  const Ahead last = turn == 1 ? gate_ : holder().ahead_;
  for (const Group& g : groups(most, last)) {
    const size_t entry = follow_at(g, most, turn, last);
    const FollowList& l = v_.follows[g.list];
    std::vector<ProjBlock> blocks;
    for (const Piece& p : g.pieces) {
      const KeptRows& m = most[p.of];
      const auto k = std::ranges::find_if(
          kept, [&](const KeptRows& x) { return x.request == m.request && x.row0 == m.row0 && x.list == m.list; });
      if (k == kept.end() || k->n <= p.skip) continue;
      blocks.push_back({follow_sets_.block(entry, m.request), p.row, std::min(p.rows, k->n - p.skip), k->pos + p.skip});
    }
    Ctl dctl{};
    if (l.lone && !blocks.empty()) {
      dctl.proj_pos = blocks[0].pos;
      dctl.proj_n = blocks[0].n;
    }
    for (auto& c : parts_) {
      if (!c->kept_host_) continue;
      auto* const w = static_cast<uint8_t*>(off(*c->kept_host_, (size_t(turn) * copy_.follows() + g.words) * kWords));
      if (l.lone)
        std::memcpy(w + kDctlAt, &dctl, sizeof dctl);
      else
        fill_proj_table(reinterpret_cast<uint32_t*>(w), l.table(), l.blocks, blocks);
    }
  }
}

}  // namespace

uint32_t places(std::span<const DraftList> lists, uint32_t requests) {
  uint32_t own = 0, blocks = 0, deepest = 0;   // `blocks`: the row blocks of the widest list over several requests
  for (const DraftList& l : lists) {
    deepest = std::max(deepest, l.deepest);
    if (l.lone) own = requests;
    else blocks = std::max(blocks, std::min(l.holds, l.rows / kEdge));
  }
  if (blocks == 0) return own;
  // Blocks deeper than a row block go through their requests' own lists and can part the others' passes.
  return own + (deepest > kEdge ? requests : (requests + blocks - 1) / blocks);
}

size_t flow_bytes(const DFlashDesc& d, const Heads& heads, uint32_t places, const Taps& taps, const Load& load) {
  const Copy c = copy_of(taps, load);
  size_t n = places * kWords + c.requests * (sizeof(Readout) + sizeof(Control));
  if (heads.heads != 0)
    n += 2 * c.requests * ring_bytes(d, heads.heads) + RingAside::bytes_of(ring_shape(d, heads.heads), c.aside) +
         2 * c.follows() * kWords;
  return n;
}

std::unique_ptr<Drafter> make_drafter(std::span<l0::Context* const> ctx, std::span<Taps* const> taps,
                                      std::vector<std::unique_ptr<Recorder>> cards, const Load& load) {
  return std::make_unique<BlockDrafter>(ctx, taps, std::move(cards), load);
}

}  // namespace mqb::speculation::dflash
