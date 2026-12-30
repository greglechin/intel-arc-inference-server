// The launches of Mistral 5's decode lists, for card r of N and any rows of any requests:
//
//   each row's embedding into the three streams
//   each block: the update before written, the mixer's read of the streams, with experts their own read beside it
//               (experts: router and latent projection -> route -> the CPU's hand-off)
//               mixer: a gated delta net or a sparse attention
//               the mixer's update written, the feed-forward's read
//               (experts: plan -> the two products -> the rows' sums, both cards' -> their norm -> the projection back)
//               the shared expert, or the dense layer
//   the streams' weighted sum through the final norm -> the head -> each row's best id
//
// Two cards: each computes its part of every update, and the launch that writes one adds the other card's, which it finds in
// its mailbox. The updates take two boxes in turn: a card fills one only when it has taken what lay in the other, and so
// has the card across.
#include "model/mistral5/record.h"

#include <array>
#include <optional>
#include <stdexcept>

#include "mqb/blocks/launch_list.h"
#include "mqb/blocks/linear.h"
#include "mqb/blocks/slot_matrix.h"
#include "mqb/fiber/tp_protocol.h"

namespace model::mistral5 {
namespace {
using namespace mqb::blocks;
namespace tp = mqb::fiber::tp;

// Where a member of the words in `m` lies on the card.
template <class Words, class T>
void* in(const std::unique_ptr<l0::Mem>& m, T Words::* member) {
  return &(m->as<Words>()->*member);
}

struct Walk {
  Share& c;
  l0::CmdList& list;
  uint32_t rows;
  const Dims& s = c.s;
  const Mistral5Desc& d = s.d;
  StepBuffers& b = c.step;
  Launch launch{list};
  Streams streams = s.streams();
  uint32_t crossings = 0;          // the updates written so far
  ExpertMail update{}, sums{};

  Walk(Share& c, l0::CmdList& into, uint32_t rows) : c(c), list(into), rows(rows) {}

  template <class T>
  void* step_word(T member) const { return in(b.words, member); }

  // `pitch`: the values from a row of `x` to the next; 0: the matrix's inputs.
  void linear(const Slot& w, const void* x, void* y, uint32_t pitch = 0) const {
    RowsLinear{matrix(w)}.record(c.kernels, launch, rows, x, y, pitch);
  }

  // --- between the cards ---
  ExpertMail mail(uint32_t landing, uint32_t turn, size_t row_bytes) const {
    const CardSeat::Landing& l = c.landings.at(landing);
    const size_t box = size_t(turn) * l.rows * row_bytes;
    return {.out = static_cast<std::byte*>(l.out[0]) + box, .in = static_cast<std::byte*>(l.in[0]) + box, .state = l.state,
            .spins = tp::spin_rounds(tp::Wait::Word, l.limit), .rank = s.at.rank};
  }
  const ExpertMail* next_update() {
    if (s.at.cards == 1) return nullptr;
    update = mail(Crossings::kUpdates, crossings++ % 2, size_t(d.hidden) * kF32);
    return &update;
  }

  // --- the streams ---
  const float* mix(const BlockWeights& w, Mix::Row row) const { return static_cast<const float*>(w.mix.ptr()) + size_t(row) * 4; }
  static const void* norm(const BlockWeights& w, size_t at) { return static_cast<const std::byte*>(w.norms.ptr()) + at; }
  Streams::Write write(const BlockWeights& w, Mix::Row gain, const void* part, const void* more) {
    return {.gain = mix(w, gain), .keep = mix(w, Mix::Row(gain + 1)), .part = part, .more = more, .mail = next_update()};
  }

  // --- a mixer: its update's part into `part`; null: another card computes it ---
  void* delta(const BlockWeights& w, uint32_t delta_at) {
    const DeltaProduct g = s.delta();
    const uint32_t runs = runs_of(rows, s.requests);
    const auto memory = c.delta_memory(delta_at);
    const auto kept = c.delta_rows(delta_at);
    const void* const words = step_word(&StepWords::row);
    linear(w.delta_in, at(b.mixer_in), at(b.y));
    linear(w.delta_gates, at(b.mixer_in), at(b.gates));
    g.rows(c.kernels, launch, rows, words, at(b.y), at(b.gates), w.delta_small.ptr(), memory, kept);
    g.walk(c.kernels, launch, runs, words, step_word(&StepWords::runs), nullptr, memory, kept, at(b.walked));
    g.keep(c.kernels, launch, runs, words, step_word(&StepWords::alone), nullptr, memory, kept);
    g.gate(c.kernels, launch, rows, at(b.walked), at(b.y), w.delta_small.ptr(), at(b.mixer_out));
    linear(w.delta_out, at(b.mixer_out), at(b.part));
    return at(b.part);
  }
  // The rows' K, V and keys into the pool; `asks`: and what they ask of it.
  void store(const TokenAttention& a, const BlockWeights& w, const TokenAttention::Cache& cache, const void* words, bool asks) {
    linear(w.sparse_in, at(b.mixer_fp8), at(b.y));
    linear(w.index_kw, at(b.mixer_in), at(b.gates));
    const auto* const small = static_cast<const std::byte*>(w.index_small.ptr());
    if (asks) {
      streams.index_norm(c.kernels, launch, rows, at(b.mixer_in), small, at(b.index_in));
      linear(w.index_q, at(b.index_in), at(b.index_y));
    }
    a.store(c.kernels, launch, rows, words, c.pages->ptr(), at(b.y), at(b.gates), asks ? at(b.index_y) : nullptr,
            small + IndexSmall::of(d).k_weight, cache, asks ? TokenAttention::Asked{at(b.q), at(b.index_q), at(b.index_w)} : TokenAttention::Asked{});
  }
  void* sparse(const TokenAttention& a, const BlockWeights& w, const TokenAttention::Cache& cache, const void* words, const void* groups,
               uint32_t stride) {
    store(a, w, cache, words, true);
    a.choose(c.kernels, launch, rows, words, c.pages->ptr(), groups, runs_of(rows, s.requests), {at(b.q), at(b.index_q), at(b.index_w)},
             cache, {at(b.scores), at(b.hist), at(b.counts), at(b.lists)}, stride);
    a.read(c.kernels, launch, rows, words, c.pages->ptr(), at(b.q), at(b.lists), cache, at(b.mixer_out));
    linear(w.sparse_out, at(b.mixer_out), at(b.part));
    return at(b.part);
  }

  // --- a feed-forward ---
  // Two matrices around a squared ReLU, over the rounded rows `feed_in`.
  void dense(const Slot& up, const Slot& down) {
    linear(up, at(b.feed_in), at(b.inner));
    streams.squared_relu(c.kernels, launch, rows, up.N, at(b.inner), at(b.inner_in));
    linear(down, at(b.inner_in), at(b.part));
  }
  // The routed experts over the rows `experts_in`, `between` behind the CPU's hand-off; what they add to the update: `more`.
  void* experts(const BlockWeights& w, const ExpertWidths& widths, const ExpertFormat& form, const mqb::experts::Host::Channel& cpu,
                std::function<void()> between) {
    ListRecorder to(list, c.kernels);
    linear(w.router, at(b.experts_in), at(b.router));
    LatentExperts::enter(to, widths, rows, at(b.router), at(b.latent));
    ExpertStep e;
    e.rows = {.rows = rows, .order = ExpertRows::Order::Planned, .several = true, .table = true, .cpu = cpu.ready != nullptr};
    e.widths = widths;
    e.weights = {.table = w.expert_row, .format = &form};
    e.room = {.route = at(b.route), .plan = at(b.plan), .inner = at(b.expert_inner), .parts = at(b.expert_parts)};
    e.in = at(b.latent);
    e.cpu = cpu;
    e.between = std::move(between);
    if (widths.split) {
      sums = mail(Crossings::kExperts, 0, size_t(widths.hidden) * kF32);
      e.sums = &sums;
    }
    ExpertLayer::step(e, LatentExperts::router(widths, rows, at(b.router), w.bias.ptr(), e.rows.cpu), to,
                      [&](const Binding& last, const ArgList& sum) {
                        to.run(last, LatentExperts::finish(sum, e.sums, norm(w, NormsAt::of(d).latent), at(b.latent_out)));
                      });
    // this card's inputs of whole rows
    const uint32_t from = widths.split ? s.at.first(widths.hidden) : 0;
    linear(w.latent_up, at(b.latent_out, from * kBf16), at(b.more), widths.hidden);
    return at(b.more);
  }

  // The rows `x` through this card's share of the head, and each one's best id.
  void head(const void* x, void* best, bool odds) {
    linear(c.w.head, x, at(b.logits));
    const std::string v = "head_rows_best_V" + std::to_string(s.vocab());
    run(c.kernels, launch, {v, "head_rows_best_parts", 256, s.vocab() / 1024, rows}, at(b.logits), at(b.best_parts), uint32_t(odds));
    run(c.kernels, launch, {v, "head_rows_best_rows", 256, 1, rows}, at(b.best_parts), best, s.at.rank * s.vocab());
  }

  // --- the drafting layer ---
  // The rows of `ids` and the hidden rows numbered `rows_of` in `table`, through their norms and the product over both, into
  // `mixer_in` and `mixer_fp8` behind the attention's norm, and the layer's row itself into `streams`.
  void fuse(const DraftWeights& w, const void* ids, const void* table, const void* rows_of, bool feeds) {
    const auto* const norms = static_cast<const float*>(w.norms.ptr());
    auto* const pair = static_cast<uint16_t*>(at(b.inner_in));
    const uint32_t pitch = 2 * d.hidden;
    streams.plain(c.kernels, launch, rows, {.start = {c.embed, ids}, .a = {.norm = norms, .fp8 = pair}, .pitch = pitch});
    streams.plain(c.kernels, launch, rows, {.start = {table, rows_of}, .a = {.norm = norms + d.hidden, .fp8 = pair + d.hidden}, .pitch = pitch});
    linear(w.fuse, pair, at(b.part));
    const NormsAt n = NormsAt::of(d);
    streams.plain(c.kernels, launch, rows,
                  {.part = at(b.part), .sum = at(b.streams), .a = {.norm = norm(w.block, n.mixer), .raw = at(b.mixer_in), .fp8 = at(b.mixer_fp8)},
                   .b = {.norm = feeds ? norm(w.block, n.experts) : nullptr, .raw = feeds ? at(b.experts_in) : nullptr}});
  }
};

}  // namespace

uint32_t record_step(Share& c, uint32_t rows, uint32_t reach, const mqb::experts::Host* host, l0::CmdList& into) {
  Walk t(c, into, rows);
  StepBuffers& b = c.step;
  const Mistral5Desc& d = c.s.d;
  const uint32_t stride = score_stride(reach, c.s.max_len);
  const LatentExperts form;
  const NormsAt n = NormsAt::of(d);
  Streams::Start start{c.embed, t.step_word(&StepWords::id)};
  Streams::Write pending{};
  const auto read_and_write = [&](const Streams::Read& x, const Streams::Read& y) {
    t.streams.step(c.kernels, t.launch, rows, at(b.streams), start, pending, x, y);
    start = {};
    pending = {};
  };

  for (uint32_t l = 0; l < d.blocks.size(); ++l) {
    into.layer(l);
    const Block& block = d.blocks[l];
    const BlockWeights& w = c.w.blocks[l];
    const bool moe = block.feed == Feed::Experts, here = c.s.sparse_here(block);
    read_and_write({.mix = t.mix(w, Mix::ReadMixer), .norm = t.norm(w, n.mixer), .raw = at(b.mixer_in), .fp8 = here ? at(b.mixer_fp8) : nullptr},
                   moe ? Streams::Read{.mix = t.mix(w, Mix::ReadExperts), .norm = t.norm(w, n.experts), .raw = at(b.experts_in)} : Streams::Read{});
    // the mixer, its update and the feed-forward's own read behind it
    const auto mixer = [&] {
      const void* const part = block.mixer == Mixer::Delta ? t.delta(w, block.mixer_at)
                               : here ? t.sparse(Dims::kLayer, w, c.pool[block.mixer_at].cache(), t.step_word(&StepWords::row),
                                                 t.step_word(&StepWords::groups), stride)
                                      : nullptr;
      pending = t.write(w, Mix::GainMixer, part, nullptr);
      if (block.feed == Feed::None) return;
      read_and_write({.mix = t.mix(w, Mix::ReadFeed), .norm = t.norm(w, n.feed), .fp8 = at(b.feed_in)}, {});
      if (moe) t.dense(w.shared_up, w.shared_down);
      else t.dense(w.dense_up, w.dense_down);
    };
    const void* more = nullptr;
    if (moe) {
      const bool cpu = host && rows <= mqb::experts::Host::kRows && host->has(c.s.at.rank, block.feed_at);
      more = t.experts(w, c.s.experts(), form, cpu ? host->channel(c.s.at.rank, rows, block.feed_at) : mqb::experts::Host::Channel{}, mixer);
    } else {
      mixer();
    }
    if (block.feed != Feed::None) pending = t.write(w, Mix::GainFeed, at(b.part), more);
  }

  into.layer(uint32_t(d.blocks.size()));
  const auto* const last = static_cast<const float*>(c.w.norm.ptr());
  read_and_write({.mix = last + d.hidden, .norm = last, .raw = at(b.mixer_in)}, {});
  if (t.crossings % 2 != 0) throw std::logic_error("mistral5: a step with an odd number of updates leaves its boxes out of turn");
  t.head(at(b.mixer_in), at(b.best), false);

  if (c.s.draft_here()) {   // the drafting layer's K and V of the positions in front of the rows'
    const DraftWeights& w = *c.w.draft;
    const size_t row = size_t(d.hidden) * kBf16;
    into.copy(at(c.state.hidden, c.s.requests * row), at(b.mixer_in), rows * row);
    t.fuse(w, t.step_word(&StepWords::id), at(c.state.hidden), in(b.behind, &BehindWords::hidden), false);
    t.store(Dims::kDraftLayer, w.block, c.pool.back().cache(), in(b.behind, &BehindWords::row), false);
    t.streams.copy(c.kernels, t.launch, runs_of(rows, c.s.requests), at(c.state.hidden), at(c.state.hidden), in(b.behind, &BehindWords::held));
  }
  return c.s.sparse_layers() == 0 || stride >= c.s.max_len ? UINT32_MAX : stride;
}

void record_keep(Share& c, uint32_t rows, l0::CmdList& into) {
  Walk t(c, into, rows);
  const uint32_t runs = runs_of(rows, c.s.requests);
  const void *const words = t.step_word(&StepWords::row), *const kept = &c.step.keep->as<KeepRows>()->keep.runs,
             *const path = &c.step.keep->as<KeepRows>()->keep.path;
  const DeltaProduct g = c.s.delta();
  for (const Block& block : c.s.d.blocks) {
    if (block.mixer == Mixer::Delta) {
      const auto memory = c.delta_memory(block.mixer_at);
      const auto from = c.delta_rows(block.mixer_at);
      g.walk(c.kernels, t.launch, runs, words, kept, path, memory, from, nullptr);
      g.keep(c.kernels, t.launch, runs, words, kept, path, memory, from);
    } else if (c.s.trees && c.s.sparse_here(block)) {
      Dims::kLayer.keep(c.kernels, t.launch, runs, words, c.pages->ptr(), kept, path, c.pool[block.mixer_at].cache());
    }
  }
  if (!c.s.draft_here()) return;
  if (c.s.trees)
    Dims::kDraftLayer.keep(c.kernels, t.launch, runs, in(c.step.behind, &BehindWords::row), c.pages->ptr(), kept, path, c.pool.back().cache());
  t.streams.copy(c.kernels, t.launch, runs, at(c.state.hidden), at(c.state.hidden), in(c.step.keep, &KeepRows::held));
}

void record_draft(Share& c, const DraftRoom& room, uint32_t rows, uint32_t step, void* drafted, l0::CmdList& into) {
  Walk t(c, into, rows);
  StepBuffers& b = c.step;
  const Mistral5Desc& d = c.s.d;
  const size_t bytes = size_t(rows) * d.hidden * kBf16;
  auto* const words = static_cast<DraftWords*>(room.words);
  if (!c.s.draft_here()) {
    into.wait_event(static_cast<ze_event_handle_t>(drafted));
    into.copy(at(b.mixer_in), c.landings.at(Crossings::kDraft).in.back(), bytes);
    return t.head(at(b.mixer_in), room.best, true);
  }
  const DraftWeights& w = *c.w.draft;
  const NormsAt n = NormsAt::of(d);
  t.fuse(w, &words->id, step == 0 ? at(c.state.hidden) : room.hidden, &words->hidden, true);
  // the experts read the row in front of the attention, the shared expert the one behind it
  const LatentExperts form;
  const void* const more = t.experts(w.block, c.s.draft_experts(), form, {}, [&] {
    const void* const part = t.sparse(Dims::kDraftLayer, w.block, c.pool.back().cache(), &words->row, &words->groups, score_stride(c.s.max_len, c.s.max_len));
    t.streams.plain(c.kernels, t.launch, rows,
                    {.start = {at(b.streams), nullptr}, .part = part, .sum = at(b.streams), .a = {.norm = t.norm(w.block, n.feed), .fp8 = at(b.feed_in)}});
    t.dense(w.block.shared_up, w.block.shared_down);
  });
  t.streams.plain(c.kernels, t.launch, rows,
                  {.start = {at(b.streams), nullptr}, .part = at(b.part), .more = more,
                   .a = {.norm = static_cast<const float*>(w.norms.ptr()) + 2 * size_t(d.hidden), .raw = at(b.mixer_in)}});
  if (c.s.at.cards > 1) {
    for (void* to : c.landings.at(Crossings::kDraft).out) into.copy(to, at(b.mixer_in), bytes);
    into.barrier_signal(static_cast<ze_event_handle_t>(drafted));
  }
  t.streams.copy(c.kernels, t.launch, rows, at(b.mixer_in), room.hidden, &words->held);
  t.head(at(b.mixer_in), room.best, true);
}

}  // namespace model::mistral5
