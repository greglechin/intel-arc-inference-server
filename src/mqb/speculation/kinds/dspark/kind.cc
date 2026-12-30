#include "mqb/speculation/kinds/dspark/kind.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/round_parts.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "mqb/blocks/control.h"
#include "mqb/speculation/chat_pieces.h"
#include "mqb/speculation/dflash/dflash_control.h"
#include "mqb/speculation/kinds/ring_aside.h"
#include "mqb/speculation/request_sets.h"

namespace mqb::speculation::dspark {
namespace {

using blocks::Control;
using mqb::engine::Candidates;
using Ctl = speculation::dflash::DFlashCtl;
using Shape = BlockHead::Shape;

constexpr uint32_t kBlock = 8;   // the rows of a list
// The recorded lists of kept rows a card holds: many more than two submissions carry, a list a request each.
constexpr uint32_t kFollows = 128;

struct Words {
  Control ctrl;
  Ctl draft, follow;
};

// The bytes of K, or V, on a card: a position of a layer, and a request's rings.
struct Sizes {
  explicit Sizes(const Shape& s)
      : row(size_t(s.heads) * s.head_dim * 2), window(size_t(s.window_layers) * s.window * row) {}
  size_t row, window;
};
RingShape ring_of(const Shape& s) {
  return {.layers = s.window_layers, .window = s.window, .row = Sizes(s).row, .newest = s.tap_bytes};
}

class BlockPart final : public Part {
 public:
  BlockPart(l0::Context& ctx, Taps& taps, uint32_t card, uint32_t cards, const Load::Aside& aside)
      : ctx_(ctx), taps_(taps), head_(*taps.block_head()), shape_(head_.shape()), seat_{card, cards},
        size_(shape_), words_(ctx, l0::MemKind::Device, taps.requests() * sizeof(Words)),
        host_(ctx, l0::MemKind::Host, taps.requests() * sizeof(Words)),
        said_(ctx, l0::MemKind::Host, taps.requests() * sizeof(Control)), aside_(ctx, ring_of(shape_), aside),
        kept_(taps.requests(), kFollows),
        follows_(kFollows) {
    std::memset(host_.ptr(), 0, host_.size());
    std::memset(said_.ptr(), 0, said_.size());
    drafts_.resize(taps.requests());
  }

  static size_t bytes_of(const Shape& s, uint32_t requests, const Load::Aside& aside) {
    return requests * sizeof(Words) + RingAside::bytes_of(ring_of(s), aside);
  }
  size_t bytes() const override { return words_.size() + aside_.bytes(); }

  void reset(Request r, l0::CmdList& now) override {
    aside_.forget(r);
    for (const Bytes& b : state(r)) now.fill(const_cast<void*>(b.base), 0u, b.bytes);
  }

  // The image of a chat: the rings' K, then V, each [layers][window][every head], then the tap row, which every card
  // holds and the first one saves.
  void state_pieces(Request r, uint32_t pos, size_t at, bool load, bool snapshot,
                    std::vector<mnemosyne::CopyPiece>& out) override {
    const BlockHead::Memory m = head_.memory(r);
    const size_t rows = size_t(shape_.window_layers) * shape_.window;
    RingAside::Saved saved;
    if (snapshot) saved = aside_.saving(r, pos, ring(m));
    for (void* const base : {m.window_k, m.window_v}) {
      if (!snapshot) out.push_back(share_piece(seat_, {bytes_at(base), size_.row, m.window_at}, 0, rows, at, 0));
      for (const RingAside::Run& x : base == m.window_k ? saved.k : saved.v) {
        const size_t offset = x.live ? m.window_at + x.first * size_.row : x.offset;
        out.push_back(share_piece(seat_, {x.dev, size_.row, offset}, 0, x.rows, at, x.first));
        out.back().rewritten = x.live;
      }
      at += rows * seat_.cards * size_.row;
    }
    if (load || seat_.rank == 0)
      out.push_back({.card = seat_.rank, .dev = snapshot ? saved.newest : bytes_at(m.tap), .at = at,
                     .row_bytes = shape_.tap_bytes, .rewritten = saved.live});
  }
  // A position is written once, behind the step or prompt chunk whose rows the model kept, as the model's own K/V row
  // is; a draft writes none. So nothing below a save's end changes while it runs.
  void kv_pieces(Request r, uint32_t begin, uint32_t end, size_t at, bool load,
                 std::vector<mnemosyne::CopyPiece>& out) override {
    (void)load;
    if (begin == end) return;
    const BlockHead::Memory m = head_.memory(r);
    for (void* const base : {m.full_k, m.full_v})
      for (uint32_t l = 0; l < shape_.full_layers; ++l) {
        out.push_back(share_piece(seat_, {bytes_at(base), size_.row, m.full_at},
                                           size_t(l) * taps_.max_len() + begin, end - begin, at, 0));
        at += size_t(end - begin) * seat_.cards * size_.row;
      }
  }

  l0::CmdList* list(const Pass& pass, uint32_t) override { return draft(pass.blocks[0].request); }
  l0::CmdList* draft(Request r) {
    std::unique_ptr<l0::CmdList>& l = drafts_.at(r);
    if (!l) {
      common::round_count(common::RoundCount::Lists);
      l0::CmdList into = l0::CmdList::regular(ctx_);
      Words& w = words_.as<Words>()[r];
      const Words& from = host_.as<Words>()[r];
      into.copy(&w.ctrl, &from.ctrl, sizeof(Control));
      into.copy(&w.draft, &from.draft, sizeof(Ctl));
      head_.draft(head_.memory(r), &w.ctrl, &w.draft, into);
      into.copy(said_.as<Control>() + r, &w.ctrl, sizeof(Control));
      into.close();
      l = std::make_unique<l0::CmdList>(std::move(into));
    }
    return l.get();
  }
  // Every card's ids, for the conductor to hold against one another.
  Candidates found(const Pass& pass, uint32_t) override {
    Candidates c;
    if (seat_.cards == 1) return c;
    const Request r = pass.blocks[0].request;
    c.ids = said_.as<Control>()[r].cur_token + 1;
    c.rows = shape_.depth;
    return c;
  }
  std::span<const uint32_t> drafted(Request r) const {
    return {said_.as<Control>()[r].cur_token + 1, shape_.depth};
  }
  Words& host(Request r) { return host_.as<Words>()[r]; }

  void follow(std::span<const KeptRows> most, uint32_t, std::vector<l0::CmdList*>& out) override {
    for (const KeptRows& k : most) {
      const void* const taps = taps_.step_taps(k.list);
      if (!taps) throw std::logic_error("speculation::dspark: rows are kept of a step whose list leaves no taps");
      const Request of[1] = {k.request};
      const RequestSets::Place p = kept_.place(follow_kind(taps, k.row0, k.n), of, 1);
      std::unique_ptr<l0::CmdList>& l = follows_[p.at];
      if (p.record) {
        common::round_count(common::RoundCount::Lists);
        l0::CmdList into = l0::CmdList::regular(ctx_);
        Words& w = words_.as<Words>()[k.request];
        into.copy(&w.follow, &host_.as<Words>()[k.request].follow, sizeof(Ctl));
        head_.follow(head_.memory(k.request), &w.follow,
                     static_cast<const uint8_t*>(taps) + size_t(k.row0) * taps_.rows().row_bytes(), k.n, into);
        into.close();
        l = std::make_unique<l0::CmdList>(std::move(into));
      }
      out.push_back(l.get());
    }
  }

  void overwrites(const PromptTaps& taps, std::vector<Bytes>& out) override {
    if (taps.n == 0) return;
    for (const Bytes& b : state(taps.request)) out.push_back(b);
    aside_.writes(taps.request, taps.pos, taps.n, out);
  }
  void points_over() override { aside_.over(); }
  void record_prompt(const PromptTaps& taps, l0::CmdList& into, void* scratch, size_t scratch_bytes) override {
    if (taps.n != 0) {
      const BlockHead::Memory m = head_.memory(taps.request);
      aside_.before(taps.request, taps.pos, taps.n, ring(m), into);
      head_.prompt(m, taps.rows, taps.pos, taps.n, scratch, scratch_bytes, into);
    }
    if (taps.snap) aside_.point(taps.request, taps.pos + taps.n);
  }

 private:
  using State = std::array<Bytes, 3>;   // the rings' K and V, the tap row
  // A number for `n` rows from row `row0` of the taps at `taps`.
  uint32_t follow_kind(const void* taps, uint32_t row0, uint32_t n) {
    auto at = std::ranges::find(tapped_, taps);
    if (at == tapped_.end()) at = tapped_.insert(at, taps);
    return (uint32_t(at - tapped_.begin()) * taps_.most_step_rows() + row0) * kBlock + n - 1;
  }
  State state(Request r) const {
    const BlockHead::Memory m = head_.memory(r);
    return {{{m.window_k, size_.window}, {m.window_v, size_.window}, {m.tap, shape_.tap_bytes}}};
  }
  static RingAt ring(const BlockHead::Memory& m) { return {m.window_k, m.window_v, m.tap}; }
  static uint8_t* bytes_at(const void* p) { return static_cast<uint8_t*>(const_cast<void*>(p)); }

  l0::Context& ctx_;
  Taps& taps_;
  BlockHead& head_;
  const Shape shape_;
  const mqb::engine::Seat seat_;
  const Sizes size_;
  l0::Mem words_, host_, said_;   // a request each; said_: the Control its last draft left
  RingAside aside_;
  std::vector<std::unique_ptr<l0::CmdList>> drafts_;                        // by request
  RequestSets kept_;                          // which request's kept rows follows_ are recorded for
  std::vector<std::unique_ptr<l0::CmdList>> follows_;
  std::vector<const void*> tapped_;                    // the step taps they read
};

class BlockDrafter final : public Drafter {
 public:
  BlockDrafter(std::span<l0::Context* const> ctx, std::span<Taps* const> taps, const Load& load)
      : drafted_(taps[0]->requests()) {
    const Shape s = taps[0]->block_head()->shape();
    const uint32_t requests = taps[0]->requests(), cards = uint32_t(taps.size());
    const Sizes z(s);
    f_.name = "DSpark";
    f_.most = load.most ? std::min(load.most, s.depth) : s.depth;
    f_.whole_block = true;
    f_.window = taps[0]->max_len();
    f_.passes = {kBlock, kBlock, {{.rows = kBlock, .first = 0, .span = requests, .holds = 1}}};
    f_.together = true;
    f_.follows.lists = true;
    f_.follows.rows = taps[0]->most_step_rows();
    f_.key = kDSpark;
    f_.chat_bytes = 2 * cards * z.window + s.tap_bytes;
    f_.kv_row_bytes = 2 * size_t(cards) * s.full_layers * z.row;
    for (uint32_t c = 0; c < cards; ++c)
      parts_.push_back(std::make_unique<BlockPart>(*ctx[c], *taps[c], c, cards, load.aside));
    for (auto& p : parts_) p->draft(0);   // the first draft of a chat records none
  }

  const Facts& facts() const override { return f_; }
  Part& part(uint32_t card) override { return *parts_.at(card); }

  void fill(const Pass& pass, bool none) override {
    if (none) return;   // it writes ids nobody reads
    const Block& b = pass.blocks[0];
    for (auto& p : parts_) {
      Words& w = p->host(b.request);
      w.ctrl.pos = b.pos;
      w.ctrl.cur_token[0] = b.anchor;
      w.draft.k = b.depth;
    }
    drafted_.at(b.request) = b;
  }
  bool joined(const Pass&, uint32_t) override { return true; }
  Readback readback(Request r) override {
    const Block& b = drafted_.at(r);
    return {.depth = b.depth, .pos = b.pos, .anchor = b.anchor, .ids = parts_[0]->drafted(r).first(b.depth)};
  }
  void follow(std::span<const KeptRows> most, std::span<const KeptRows> kept, uint32_t) override {
    for (const KeptRows& m : most) {
      const auto k = std::ranges::find(kept, m.request, &KeptRows::request);
      if (k == kept.end() || k->n == 0)
        throw std::logic_error("speculation::dspark: a list of kept rows for a request that kept none");
      for (auto& p : parts_) {
        Ctl& c = p->host(m.request).follow;
        c.proj_pos = k->pos;
        c.proj_n = k->n;
      }
    }
  }

 private:
  Facts f_;
  std::vector<std::unique_ptr<BlockPart>> parts_;
  std::vector<Block> drafted_;   // a request's last block
};

class BlockKind final : public Kind {
 public:
  std::string_view name() const override { return "DSpark"; }
  uint32_t number() const override { return kDSpark; }
  Wants wants(const Load& load) const override {
    return {.layers = {}, .window = UINT32_MAX, .most = load.most ? load.most : kBlock - 1};
  }
  bool fits(std::span<Taps* const> cards, const Load& load, std::string* why) const override {
    const auto no = [&](std::string what) {
      if (why) *why = std::move(what);
      return false;
    };
    for (Taps* t : cards)
      if (!t->block_head()) return no("the model has no block drafter of its own");
    const Shape s = cards[0]->block_head()->shape();
    if (load.most > s.depth)
      return no(std::to_string(load.most) + " drafts are more than its block gives (" + std::to_string(s.depth) + ")");
    return true;
  }
  std::vector<size_t> plan(std::span<Taps* const> cards, const Load& load) const override {
    std::vector<size_t> bytes;   // its weights, its scratch and the requests' memory are the model's
    for (Taps* t : cards)
      bytes.push_back(BlockPart::bytes_of(t->block_head()->shape(), t->requests(), load.aside));
    return bytes;
  }
  std::unique_ptr<Drafter> make(std::span<l0::Context* const> ctx, std::span<Taps* const> taps,
                                std::span<const model::CardSeat>, const Load& load) const override {
    return std::make_unique<BlockDrafter>(ctx, taps, load);
  }
};

}  // namespace

const Kind& dspark() {
  static const BlockKind k;
  return k;
}

}  // namespace mqb::speculation::dspark
