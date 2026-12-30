#include "mqb/speculation/kinds/mtp/kind.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/round_parts.h"
#include "l0/cmdlist.h"
#include "l0/memory.h"
#include "mqb/speculation/odds.h"
#include "mqb/speculation/request_sets.h"

namespace mqb::speculation::mtp {
namespace {

using mqb::engine::Candidates;

// A pass's step in the layer's terms: its list, and the row of each request in it. A list bound to its requests names
// them in rising order, one a row from the first on, which may be fewer than its rows; one that is not takes them as the
// pass has them.
struct Step {
  Step(const Pass& pass, uint32_t stage, uint32_t rows, bool bound) {
    for (const Block& b : pass.blocks) table.push_back({b.request, b.pos, b.anchor});
    if (bound) std::ranges::sort(table, {}, &StepHead::Row::request);
    for (const StepHead::Row& r : table) requests.push_back(r.request);
    list = {.rows = rows, .step = stage, .requests = bound ? std::span<const Request>(requests) : std::span<const Request>()};
  }
  Step(const Step&) = delete("its list names its own requests");
  Step& operator=(const Step&) = delete("its list names its own requests");
  uint32_t row(Request r) const { return uint32_t(std::ranges::find(requests, r) - requests.begin()); }

  std::vector<StepHead::Row> table;
  std::vector<Request> requests;
  StepList list;
};

// The drafting layer on one card: its lists, recorded once a step and number of rows, or once a set of requests.
class StepPart final : public Part {
 public:
  StepPart(l0::Context& ctx, Taps& taps, std::span<const PassList> lists, uint32_t steps)
      : ctx_(ctx), head_(*taps.step_head()), share_(taps.head()), requests_(taps.requests()), steps_(steps),
        lists_(lists.begin(), lists.end()), copies_(l0::CmdList::immediate_copy(ctx)),
        row_(ctx, l0::MemKind::Host, size_t(share_.rows) * 4) {
    const uint32_t most = head_.bound() ? head_.kept_sets() : 1;
    for (size_t i = 0; i < lists_.size() * steps_; ++i) kept_.push_back({RequestSets(requests_, most), {}});
  }

  size_t bytes() const override { return 0; }
  void reset(Request, l0::CmdList&) override {}
  void state_pieces(Request, uint32_t, size_t, bool, bool, std::vector<mnemosyne::CopyPiece>&) override {}
  void record_prompt(const PromptTaps&, l0::CmdList&, void*, size_t) override {}

  Step step(const Pass& pass, uint32_t stage) const {
    return Step(pass, stage, lists_.at(pass.list).rows, head_.bound());
  }
  // The step's list, recorded where it is not yet.
  l0::CmdList* recorded(const Pass& pass, const Step& s) {
    Kept& k = kept_.at(size_t(pass.list) * steps_ + s.list.step);
    size_t at = 0;
    if (head_.bound()) {
      const uint32_t n = uint32_t(s.requests.size());   // the kind of its set too: a list over more would step them all
      const RequestSets::Place p = k.sets.place(n, s.requests, n);
      at = p.at;
      if (p.record && at < k.lists.size()) k.lists[at] = {};   // no step of it runs: each is waited for
    }
    if (at >= k.lists.size()) k.lists.resize(at + 1);
    if (!k.lists[at].list) {
      common::round_count(common::RoundCount::Lists);
      l0::CmdList into = head_.grouped() ? l0::CmdList::regular_grouped(ctx_) : l0::CmdList::regular(ctx_);
      const std::vector<model::ListWords> words = head_.words(s.list);
      into.group([&] { for (const model::ListWords& w : words) into.copy(w.card, w.host, w.bytes); });
      k.lists[at].holds = head_.record(s.list, into);
      into.group([&] { for (const model::ListWords& w : words) into.copy(w.host, w.card, w.bytes); });
      into.close();
      k.lists[at].list = std::make_unique<l0::CmdList>(std::move(into));
    }
    return k.lists[at].list.get();
  }

  l0::CmdList* list(const Pass& pass, uint32_t stage) override {
    const Step s = step(pass, stage);
    l0::CmdList* const l = recorded(pass, s);
    head_.set(s.list, s.table);
    return l;
  }
  Candidates found(const Pass& pass, uint32_t stage) override {
    const Step s = step(pass, stage);
    Candidates c = head_.found(s.list);
    // the join writes the best id over every card's: into a copy, which joined() reads
    c.rows = uint32_t(s.table.size());
    ids_.assign(c.ids, c.ids + c.rows);
    c.ids = ids_.data();
    if (c.values) {
      values_.assign(c.values, c.values + c.rows);
      c.values = values_.data();
    }
    return c;
  }

  uint32_t id(uint32_t row) const { return ids_.at(row); }
  // Row `row`'s largest logit on this card and the sum of its share's softmax over that logit.
  std::pair<float, float> stat(const Step& s, uint32_t row) const {
    const float* const w = head_.stat(s.list) + 2 * size_t(row);
    return {w[0], w[1]};
  }
  // Row `row`'s logits on this card, read to the host: the ids [first, first + size) that are tokens.
  RowShare logits(const Step& s, uint32_t row) {
    copies_.copy(row_.ptr(), head_.logits(s.list, row), row_.size());
    copies_.host_synchronize();   // the copy engine's list runs beside the host: the row is read once it is there
    const uint32_t used = share_.vocab_used > share_.first ? share_.vocab_used - share_.first : 0;
    return {share_.first, {row_.as<float>(), std::min(share_.rows, used)}};
  }

 private:
  struct Recorded {
    std::unique_ptr<l0::CmdList> list{};
    std::shared_ptr<void> holds{};   // what its launches need
  };
  struct Kept {
    RequestSets sets;
    std::vector<Recorded> lists;
  };

  l0::Context& ctx_;
  StepHead& head_;
  const Head share_;
  const uint32_t requests_, steps_;
  const std::vector<PassList> lists_;
  std::vector<Kept> kept_;   // [list][step]
  l0::CmdList copies_;
  l0::Mem row_;
  std::vector<uint32_t> ids_, values_;
};

class StepDrafter final : public Drafter {
 public:
  StepDrafter(std::span<l0::Context* const> ctx, std::span<Taps* const> taps, const Load& load)
      : drafted_(taps[0]->requests()) {
    const StepHead& head = *taps[0]->step_head();
    const uint32_t requests = taps[0]->requests();
    f_.name = "MTP";
    f_.stepwise = true;
    f_.most = load.most ? std::min(load.most, head.depth()) : head.depth();
    f_.samples = true;
    f_.passes.edge = f_.passes.deepest = 1;
    for (const uint32_t n : head.rows()) {
      f_.passes.lists.push_back({.rows = n, .first = 0, .span = requests, .holds = std::min(n, requests)});
      if (n >= requests) break;
    }
    f_.stages = f_.most;
    f_.key = kMtp;
    for (uint32_t c = 0; c < taps.size(); ++c)
      parts_.push_back(std::make_unique<StepPart>(*ctx[c], *taps[c], f_.passes.lists, f_.stages));
    // the lists of the first requests, so the first draft of a chat records none
    for (uint32_t l = 0; l < f_.passes.lists.size(); ++l) {
      std::vector<Block> blocks;
      for (uint32_t r = 0; r < f_.passes.lists[l].holds; ++r) blocks.push_back({.request = r, .row0 = r});
      for (uint32_t s = 0; s < f_.stages; ++s)
        for (auto& p : parts_) {
          const Pass pass{l, 0, blocks};
          p->recorded(pass, p->step(pass, s));
        }
    }
  }

  const Facts& facts() const override { return f_; }
  Part& part(uint32_t card) override { return *parts_.at(card); }
  void fill(const Pass&, bool) override {}   // Part::list writes the step's table, which needs the step

  bool joined(const Pass& pass, uint32_t stage) override {
    const Step s = parts_[0]->step(pass, stage);   // every card has the same
    for (const Block& b : pass.blocks)
      drafted_.at(b.request) = b.temperature > 0.0f ? drawn(s, b) : best(s, s.row(b.request));
    return false;
  }
  Stepped stepped(Request r) override { return drafted_.at(r); }
  Readback readback(Request) override { return {}; }

 private:
  // The joined best id, its probability from every card's largest logit and sum.
  Stepped best(const Step& s, uint32_t row) const {
    float top = -INFINITY, sum = 0.0f;
    for (const auto& p : parts_) top = std::max(top, p->stat(s, row).first);
    for (const auto& p : parts_) {
      const auto [most, over] = p->stat(s, row);
      sum += over * std::exp(most - top);
    }
    return {parts_[0]->id(row), sum > 0.0f ? 1.0f / sum : 0.0f};
  }
  // The draw at the row's position, over every card's logits of the row.
  Stepped drawn(const Step& s, const Block& b) {
    std::vector<RowShare> shares;
    for (auto& p : parts_) shares.push_back(p->logits(s, s.row(b.request)));
    const Drawn d = draw_shares(shares, b.temperature, b.seed, b.pos);
    return {d.id, d.p};
  }

  Facts f_;
  std::vector<std::unique_ptr<StepPart>> parts_;
  std::vector<Stepped> drafted_;   // by request
};

class StepKind final : public Kind {
 public:
  std::string_view name() const override { return "MTP"; }
  uint32_t number() const override { return kMtp; }
  // Three drafts a chain unless the load names another number: the layer's depth is known once the model is made.
  Wants wants(const Load& load) const override { return {.layers = {}, .window = 0, .most = load.most ? load.most : 3}; }
  bool fits(std::span<Taps* const> cards, const Load& load, std::string* why) const override {
    const auto no = [&](std::string what) {
      if (why) *why = std::move(what);
      return false;
    };
    for (Taps* t : cards)
      if (!t->step_head() || t->step_head()->rows().empty()) return no("the model has no drafting layer of its own");
    const StepHead& h = *cards[0]->step_head();
    if (load.most > h.depth())
      return no(std::to_string(load.most) + " drafts are more than its layer chains (" + std::to_string(h.depth()) + ")");
    return true;
  }
  std::vector<size_t> plan(std::span<Taps* const> cards, const Load&) const override {
    return std::vector<size_t>(cards.size(), 0);   // the layer's weights and memory are the model's
  }
  std::unique_ptr<Drafter> make(std::span<l0::Context* const> ctx, std::span<Taps* const> taps,
                                std::span<const model::CardSeat>, const Load& load) const override {
    return std::make_unique<StepDrafter>(ctx, taps, load);
  }
};

}  // namespace

const Kind& mtp() {
  static const StepKind k;
  return k;
}

}  // namespace mqb::speculation::mtp
