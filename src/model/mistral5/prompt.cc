#include "model/mistral5/prompt.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

#include "model/settings.h"
#include "mqb/blocks/launch_list.h"
#include "mqb/blocks/linear.h"
#include "mqb/blocks/slot_matrix.h"

namespace model::mistral5 {

using namespace mqb::blocks;
using Fiber = mqb::fiber::UbersMeerFiber;

namespace {

enum Buffer : uint32_t { kUpdate, kUpdatePeer, kLatent, kLatentPeer };

// The places of a unit's scratch, one behind the other from `base` on (null: their sizes alone).
struct Carve {
  std::byte* base = nullptr;
  size_t used = 0;
  void* operator()(size_t bytes) {
    void* const p = base ? base + used : nullptr;
    used += (bytes + 4095) / 4096 * 4096;
    return p;
  }
};
constexpr uint32_t whole_tiles(uint32_t rows) { return round_up(rows, DenseProduct::kTile); }

size_t slab_bytes(const Dims& s) {
  const uint32_t K = std::max({s.dense_inter(), s.d.q_n(), 2 * s.d.hidden});
  return size_t(K) * kernels::linear::kPfSlabWidth * kBf16;
}

struct MixerRoom {
  void *in, *fp8, *y, *gates, *raw, *mixed, *decay, *walked, *out, *index_in, *index_y, *index_q, *index_w, *q, *hist, *counts, *lists, *slab;
  MixerRoom(Carve& c, const Dims& s, uint32_t rows) {
    const Mistral5Desc& d = s.d;
    const DeltaProduct g = s.delta();
    const size_t R = whole_tiles(rows), T = kTurnRows;
    const bool sparse = s.sparse_layers() != 0;
    in = c(R * d.hidden * kBf16);
    fp8 = c(sparse ? R * d.hidden * kBf16 : 0);
    y = c(R * std::max(g.outputs(), sparse ? TokenAttention::kProducts : 0) * kF32);
    gates = c(R * std::max(g.gates(), sparse ? TokenAttention::kKeyProducts : 0) * kF32);
    slab = c(slab_bytes(s));
    out = c(R * std::max(g.out(), sparse ? d.q_n() : 0) * kBf16);
    const size_t from = c.used;   // a mixer is one of the two
    raw = c(R * g.raw_row());
    mixed = c(R * g.mixed_row());
    decay = c(R * g.gate_row());
    walked = c(R * g.out() * kBf16);
    const size_t end = std::exchange(c.used, from);
    const size_t index = size_t(d.index.heads) * d.index.dim;
    index_in = c(sparse ? R * d.hidden * kBf16 : 0);
    index_y = c(sparse ? R * index * kF32 : 0);
    index_q = c(sparse ? R * index * kBf16 : 0);
    index_w = c(sparse ? R * d.index.heads * kF32 : 0);
    q = c(sparse ? R * d.q_n() * kBf16 : 0);
    hist = c(sparse ? T * TokenAttention::kHistRow : 0);
    counts = c(sparse ? T * TokenAttention::counts_row(score_stride(s.max_len, s.max_len)) : 0);
    lists = c(sparse ? T * TokenAttention::kListRow : 0);
    c.used = std::max(c.used, end);
  }
};

ExpertShape expert_shape(const Dims& s) { return {.experts = s.d.experts.count, .per_row = s.d.experts.top}; }

struct ExpertsRoom {
  void *router, *in, *routes, *inner, *out, *slab;
  ExpertTable table;
  ExpertsRoom(Carve& c, const Dims& s, uint32_t rows) {
    const Mistral5Desc& d = s.d;
    const size_t R = whole_tiles(rows), E = d.experts.count;
    const ExpertShape shape = expert_shape(s);
    const size_t sorted = size_t(shape.tiles(rows)) * shape.tile;
    router = c(R * s.router_n() * kF32);
    in = c(R * d.experts.hidden * kBf16);
    routes = c(R * ExpertStep::kRouteWords * kU32);
    table.counts = c((R + 63) / 64 * E * kU32);
    table.header = c((8 + E) * kU32);
    table.tiles = c(size_t(shape.tiles(rows)) * 8);
    table.rows = c(sorted * kU32);
    table.pairs = c(R * d.experts.top * kU32);
    table.items = c(size_t(shape.items(rows)) * 16);
    slab = c(slab_bytes(s));
    inner = c(sorted * s.experts().inter * kBf16);
    out = c(sorted * d.experts.hidden * kF32);
  }
};

struct FeedRoom {
  void *in, *inner, *inner_in, *part, *more, *latent, *slab;
  FeedRoom(Carve& c, const Dims& s, uint32_t rows) {
    const Mistral5Desc& d = s.d;
    const size_t R = whole_tiles(rows), I = std::max(s.dense_inter(), s.shared_inter());
    in = c(R * d.hidden * kBf16);
    inner = c(R * I * kF32);
    inner_in = c(R * I * kBf16);
    part = c(R * d.hidden * kF32);
    more = c(R * d.hidden * kF32);
    latent = c(R * d.experts.hidden * kBf16);
    slab = c(slab_bytes(s));
  }
};

struct EndRoom {
  // bf16 [requests + rows][hidden]: the row each request kept, then the chunk's
  void *hidden, *pair, *part, *in, *fp8, *y, *gates, *slab;
  EndRoom(Carve& c, const Dims& s, uint32_t rows) {
    const Mistral5Desc& d = s.d;
    const size_t R = whole_tiles(rows), D = s.draft_here() ? R : 0;
    hidden = c((s.requests + R) * d.hidden * kBf16);
    pair = c(D * 2 * d.hidden * kBf16);
    part = c(D * d.hidden * kF32);
    in = c(D * d.hidden * kBf16);
    fp8 = c(D * d.hidden * kBf16);
    y = c(D * TokenAttention::kProducts * kF32);
    gates = c(D * TokenAttention::kKeyProducts * kF32);
    slab = c(slab_bytes(s));
  }
};

size_t room_bytes(const Dims& s, uint32_t rows) {
  const auto of = [&]<class R>() {
    Carve c;
    R(c, s, rows);
    return c.used;
  };
  return std::max({of.template operator()<MixerRoom>(), of.template operator()<ExpertsRoom>(), of.template operator()<FeedRoom>(),
                   of.template operator()<EndRoom>()});
}

// The bytes of a chunk's tables at most, each on a multiple of 64: the parts of its runs, the groups of rows of the
// attention's turns, which are as wide as one request's step at least, and the drafting layer's words.
size_t tables_bytes(const Dims& s, uint32_t rows) {
  const size_t parts = s.requests + kImages, turns = rows / mqb::blocks::kRunRows + 1;
  return parts * sizeof(RunWords) + (size_t(rows) / TokenAttention::kGroup + turns + parts) * 8 + size_t(rows) * (sizeof(RowWords) + 4) +
         2 * size_t(s.requests) * 8 + 64 * (parts + turns + 4);
}

LaneSizes lane_sizes(const Dims& s) {
  const size_t R = whole_tiles(s.prompt_rows), H = s.d.hidden, L = s.d.experts.hidden, peers = s.at.cards > 1 ? 2 : 0;
  return {.ids = R * kU32, .words = R * sizeof(RowWords), .tables = tables_bytes(s, s.prompt_rows),
          .streams = R * s.d.streams * H * kBf16, .experts_in = R * H * kBf16, .update = R * H * kBf16,
          .update_peer = peers * R * H * kBf16, .latent = R * L * kBf16, .latent_peer = peers / 2 * R * L * kBf16};
}

uint32_t lanes_of(const Dims& s) { return s.at.cards > 1 ? kMistral5.prompt.exchange.at(s.at.cards).lanes : 1; }

void* offset(void* p, size_t bytes) { return p ? static_cast<std::byte*>(p) + bytes : nullptr; }

}  // namespace

Prompt::Prompt(Share& c, Images& images, mqb::experts::Experts* experts, l0::CmdList& list, void* best, void* best_host)
    : c_(c), images_(images), experts_(experts), list_(list), best_(best), best_host_(best_host), units_(chunk_units(c.s.d)),
      state_(c.state_rows()), state_bytes_(c.state_bytes()), lanes_(lanes_of(c.s)) {
  const auto card = [](std::string_view) { return l0::MemKind::Device; };
  for (Lane& l : lanes_) gs::allocate<l0::Mem>(c.ctx, l.b, lane_sizes(c.s), card);
  room_ = std::make_unique<l0::Mem>(c.ctx, l0::MemKind::Device, room_bytes(c.s, c.s.prompt_rows));
  last_rows_ = std::make_unique<l0::Mem>(c.ctx, l0::MemKind::Device, size_t(c.s.requests) * c.s.d.hidden * kBf16);
}

Prompt::~Prompt() = default;   // the card engine has waited for the prompt list

size_t Prompt::bytes(const Dims& s) {
  return lanes_of(s) * gs::bytes(lane_sizes(s)) + room_bytes(s, s.prompt_rows) + size_t(s.requests) * s.d.hidden * kBf16;
}

mqb::prefill::Room Prompt::room_of(const Dims& s) {
  return {.rows = s.prompt_rows, .requests = s.requests, .image = true, .images = kImages};
}

std::vector<mqb::experts::Lend::Region> Prompt::idle() const {
  std::vector<mqb::experts::Lend::Region> r{{.ptr = room_->ptr(), .bytes = room_->size(), .buffer = "the prompt units' scratch"}};
  for (const Lane& l : lanes_)
    for (const std::unique_ptr<l0::Mem>* m : {&l.b.streams, &l.b.experts_in, &l.b.update, &l.b.update_peer})
      if (*m) r.push_back({.ptr = (*m)->ptr(), .bytes = (*m)->size(), .buffer = "a prompt chunk's rows"});
  return r;
}

void* Prompt::buffer(uint32_t lane, uint32_t buffer) const {
  const LaneBuffers& b = lanes_.at(lane).b;
  switch (buffer) {
    case kUpdate: return at(b.update);
    case kUpdatePeer: return at(b.update_peer);
    case kLatent: return at(b.latent);
    default: return at(b.latent_peer);
  }
}

// --- a call ----------------------------------------------------------------------------------------------------------

void Prompt::begin(const mqb::prefill::Plan& plan, std::span<const mqb::prefill::Run> runs) {
  set_before_ = image_set_;   // what dropped() puts back, first: it is called where this throws too
  plan_ = &plan;
  const Dims& s = c_.s;
  const std::vector<uint32_t> starts = mqb::prefill::starts(plan);
  uint32_t total = 0, widest = 0;
  for (const mqb::prefill::Chunk& c : plan.chunks) total += c.rows, widest = std::max(widest, c.rows);

  ahead_ = false;
  if (experts_) {
    if (!experts_->holds_all(widest))
      for (const mqb::prefill::Walk& w : plan.walks) {
        uint32_t rows = 0;
        for (uint32_t c = w.chunk0; c < w.chunk0 + w.chunks; ++c) rows += plan.chunks[c].rows;
        ahead_ = ahead_ || rows >= kMistral5.experts->copy_from_rows;
      }
    experts_->take_scratch(ahead_, widest);
  }

  uint32_t* const ids = ids_.take<uint32_t>(c_.ctx, total);
  RowWords* const words = words_.take<RowWords>(c_.ctx, total);
  std::vector<std::byte> tables;
  staged_.assign(plan.chunks.size(), {});
  snaps_.clear();
  uint32_t next = 0, place = 0;
  for (size_t n = 0; n < plan.chunks.size(); ++n) {
    const mqb::prefill::Chunk& chunk = plan.chunks[n];
    Staged& g = staged_[n];
    g.ids = size_t(next) * kU32;
    g.words = size_t(next) * sizeof(RowWords);
    g.tables = tables.size();
    const auto put = [&]<class T>(const std::vector<T>& v) {
      tables.resize((tables.size() + 63) / 64 * 64);
      const size_t at = tables.size();
      tables.resize(at + v.size() * sizeof(T));
      if (!v.empty()) std::memcpy(tables.data() + at, v.data(), v.size() * sizeof(T));
      return at - g.tables;
    };
    tables.resize((tables.size() + 63) / 64 * 64);
    g.tables = tables.size();
    mqb::prefill::chunk_ids(chunk, runs, starts, ids + next);

    // each request's rows side by side, whatever parts they are cut into
    struct Of {
      uint32_t request, row0, pos, rows, parts;
    };
    std::vector<Of> of;
    std::vector<std::vector<RunWords>> waves;
    uint32_t run = UINT32_MAX, deepest = 0;
    for (const mqb::prefill::Part& p : chunk.parts) {
      if (p.run != run) of.push_back({p.request, p.row0, p.pos, 0, 0}), run = p.run;
      Of& o = of.back();
      o.rows += p.rows;
      if (waves.size() <= o.parts) waves.emplace_back();
      waves[o.parts++].push_back({p.row0, p.rows, p.request, 1});
      deepest = std::max(deepest, p.pos + p.rows);
    }
    std::vector<std::array<uint32_t, 2>> held, start;
    for (const Of& o : of) {
      chain_words({words + next, chunk.rows}, o.row0, o.rows, o.request, o.pos, o.request * s.table_pages());
      start.push_back({o.request, o.request});
      held.push_back({s.requests + o.row0 + o.rows - 1, o.request});
    }
    for (const std::vector<RunWords>& w : waves) g.waves.push_back({put(w), uint32_t(w.size())});

    // the attention's turns: as many rows as the step's scores have room for at this depth
    g.stride = score_stride(deepest, s.max_len);
    const uint32_t turn = !c_.step.scores ? chunk.rows : std::min<uint32_t>(kTurnRows, uint32_t(c_.step.scores->size() / (size_t(g.stride) * kF32)));
    for (uint32_t row0 = 0; row0 < chunk.rows; row0 += turn) {
      const uint32_t end = std::min(chunk.rows, row0 + turn);
      std::vector<std::array<uint32_t, 2>> groups;
      for (const Of& o : of)
        for (uint32_t r = std::max(row0, o.row0); r < std::min(end, o.row0 + o.rows);) {
          const uint32_t n = std::min({TokenAttention::kGroup, end - r, o.row0 + o.rows - r});
          groups.push_back({r - row0, n});
          r += n;
        }
      g.turns.push_back({put(groups), row0, end - row0, uint32_t(groups.size())});
    }

    if (s.draft_here()) {
      std::vector<RowWords> behind(words + next, words + next + chunk.rows);
      std::vector<uint32_t> hidden(chunk.rows);
      for (uint32_t m = 0; m < chunk.rows; ++m) {
        hidden[m] = behind[m].parent == RowWords::kNone ? behind[m].request : s.requests + behind[m].parent;
        behind[m].pos = behind[m].pos == 0 ? RowWords::kNone : behind[m].pos - 1;
      }
      g.behind = put(behind);
      g.hidden = put(hidden);
      g.start = put(start);
      g.start_n = uint32_t(start.size());
      g.held = put(held);
      g.held_n = uint32_t(held.size());
    }
    g.table_bytes = tables.size() - g.tables;
    if (g.table_bytes > lanes_[0].b.tables->size()) throw std::logic_error("mistral5: a prompt chunk's tables are larger than a lane's");

    // the snapshot points: an image each, a walk's in one set, the next one's in the other
    if (chunk.index == 0 && std::exchange(place, 0) != 0) image_set_ ^= 1;
    for (const mqb::prefill::Part& p : chunk.parts) {
      if (!p.snap) continue;   // every point has an image, also one the walk ends at: a later step writes the state
      if (place == kImages) throw std::logic_error("mistral5: a walk with more snapshot points than images");
      if (std::unique_ptr<l0::Mem>& m = images_.set[image_set_]; !m)
        m = std::make_unique<l0::Mem>(c_.ctx, l0::MemKind::Host, kImages * state_bytes_);
      snaps_.push_back({uint32_t(&p - plan.parts.data()), p.request, p.pos + p.rows, image_set_ * kImages + place++});
    }
    next += chunk.rows;
  }
  if (place) image_set_ ^= 1;
  std::byte* const to = tables_.take<std::byte>(c_.ctx, tables.size());
  std::ranges::copy(tables, to);
}

void Prompt::end(const mqb::prefill::Plan& plan, std::span<const uint32_t>) {
  // the scratch to the host's experts, unless a prompt goes on: its next call would take it back at once
  bool goes_on = false;
  std::vector<bool> ended(c_.s.requests, false), read(c_.s.requests, false);
  for (const mqb::prefill::Part& p : plan.parts) read[p.request] = true, ended[p.request] = ended[p.request] || p.last;
  for (uint32_t r = 0; r < c_.s.requests; ++r) goes_on = goes_on || (read[r] && !ended[r]);
  if (experts_ && !goes_on) experts_->give_scratch();
  for (Lane& l : lanes_) l.ahead.reset();
  plan_ = nullptr;
}

void Prompt::dropped() {
  image_set_ = set_before_;
  snaps_.clear();
  for (Lane& l : lanes_) l.ahead.reset();
  if (experts_) experts_->give_scratch();
  plan_ = nullptr;
}

uint8_t* Prompt::image_of(uint32_t r, uint32_t pos) const {
  for (const Snap& s : snaps_)
    if (s.request == r && s.pos == pos) return image_at(s.image);
  return nullptr;
}

mqb::prefill::PromptUnits::Image Prompt::image(const mqb::prefill::Chunk& chunk) const {
  return mqb::prefill::images_of(chunk, uint32_t(chunk.parts.data() - plan_->parts.data()), snaps_, state_bytes_,
                                [&](uint32_t i) { return image_at(i); });
}

// --- a unit's launches -----------------------------------------------------------------------------------------------

struct Prompt::Walk {
  Prompt& p;
  const mqb::prefill::Chunk& chunk;
  const Staged& staged;
  Lane& lane;
  At& cross;
  const uint32_t u;
  Share& c = p.c_;
  const Dims& s = c.s;
  const Mistral5Desc& d = s.d;
  l0::CmdList& list = p.list_;
  const uint32_t rows = chunk.rows;
  mqb::blocks::Launch launch{list};
  Streams streams = s.streams();
  Carve room{p.room_->as<std::byte>()};

  const ChunkUnit& unit() const { return p.units_[u]; }
  const Block& block() const { return d.blocks[unit().block]; }
  const BlockWeights& w() const { return c.w.blocks[unit().block]; }
  const void* table(size_t at_bytes) const { return at(lane.b.tables, at_bytes); }
  const void* words(uint32_t row0 = 0) const { return at(lane.b.words, row0 * sizeof(RowWords)); }

  // A product over the chunk's rows. A matrix that is no whole tiles of columns is read as it lies, any other unpacked.
  void linear(const Slot& m, const void* x, void* y, void* slab, Sums out = Sums::F32, uint32_t pitch = 0) const {
    const RowsLinear packed{matrix(m)};
    if (m.N % DenseProduct::kTile != 0) return packed.record(c.kernels, launch, rows, x, y, pitch);
    const PromptLinear l{.w = packed.w, .product = {.out = out, .in_pitch = pitch}, .slab = slab};
    l.record(c.kernels, launch, [&](void* to, uint32_t n0, uint32_t n) { packed.unpack(c.kernels, launch, to, n0, n); }, rows,
             whole_tiles(rows), x, y, m.N);
  }

  // --- between the cards ---
  // Which card has a part of the update of unit `n`: every one, but of a sparse attention the one that holds it.
  bool sends(uint32_t n, uint32_t card) const {
    const ChunkUnit& x = p.units_[n];
    if (x.kind != ChunkUnit::Kind::Mixer || d.blocks[x.block].mixer != Mixer::Sparse) return true;
    return sparse_card(d.blocks[x.block].mixer_at, s.at.cards) == card;
  }
  Fiber::Crossing crossing(uint32_t n) const {
    const ChunkUnit& x = p.units_[n];
    const bool latent = x.kind == ChunkUnit::Kind::Experts;
    std::vector<Fiber::Copy> all = chunk.split.to_others({0, rows});
    std::erase_if(all, [&](const Fiber::Copy& e) { return !sends(n, e.from); });
    // Two landings in turn: a card sends into one again only behind the arrival of the update between, which the other card
    // sent when it had read this one.
    const size_t row = size_t(latent ? d.experts.hidden : d.hidden) * kBf16;
    const size_t landing = latent ? 0 : size_t(x.update % 2) * whole_tiles(s.prompt_rows) * row;
    return {n, 0, std::move(all), {{latent ? kLatent : kUpdate, latent ? kLatentPeer : kUpdatePeer, 0, landing, row}}, Fiber::Dst::Free};
  }
  // The update that unit `n` computed, for the launch that writes it.
  Streams::Write write(uint32_t n) {
    cross.arrive(crossing(n));
    const ChunkUnit& x = p.units_[n];
    const BlockWeights& of = c.w.blocks[x.block];
    const Mix::Row gain = x.kind == ChunkUnit::Kind::Mixer ? Mix::GainMixer : Mix::GainFeed;
    const auto* const mix = static_cast<const float*>(of.mix.ptr());
    Streams::Write a{.gain = mix + size_t(gain) * 4, .keep = mix + (size_t(gain) + 1) * 4};
    if (sends(n, s.at.rank)) a.own = at(lane.b.update);
    if (s.at.cards > 1 && sends(n, 1 - s.at.rank))
      a.peer = at(lane.b.update_peer, size_t(x.update % 2) * whole_tiles(s.prompt_rows) * d.hidden * kBf16);
    if (!a.own) std::swap(a.own, a.peer);
    return a;
  }
  Streams::Read read(Mix::Row mix, size_t norm, void* raw, void* fp8) const {
    return {.mix = static_cast<const float*>(w().mix.ptr()) + size_t(mix) * 4,
            .norm = static_cast<const std::byte*>(w().norms.ptr()) + norm, .raw = raw, .fp8 = fp8};
  }

  // --- the snapshot points ---
  // Tensor `t` of the state (Share::state_rows) into the images of the points that end the chunk's parts of wave `wave`.
  void keep(uint32_t t, uint32_t wave) const {
    size_t to = 0;
    std::vector<mqb::mnemosyne::CopyPiece> none;
    for (uint32_t i = 0; i < t; ++i) to = c.state_piece(p.state_[i], 0, to, none);
    const uint32_t part0 = uint32_t(chunk.parts.data() - p.plan_->parts.data());
    for (const Snap& x : p.snaps_) {
      if (x.part < part0 || x.part >= part0 + chunk.parts.size()) continue;
      uint32_t of = 0;   // the part's number among its run's in the chunk
      for (uint32_t i = x.part; i > part0 && p.plan_->parts[i - 1].run == p.plan_->parts[x.part].run; --i) ++of;
      if (of != wave) continue;
      std::vector<mqb::mnemosyne::CopyPiece> pieces;
      c.state_piece(p.state_[t], x.request, to, pieces);
      for (const mqb::mnemosyne::CopyPiece& e : pieces) list.copy(p.image_at(x.image) + e.at, e.dev, e.row_bytes);
    }
  }

  // --- the units ---
  void open() {
    list.copy(at(lane.b.ids), p.ids_.as<std::byte>() + staged.ids, size_t(rows) * kU32);
    list.copy(at(lane.b.words), p.words_.as<std::byte>() + staged.words, size_t(rows) * sizeof(RowWords));
    if (staged.table_bytes) list.copy(at(lane.b.tables), p.tables_.as<std::byte>() + staged.tables, staged.table_bytes);
    if (!p.ahead_) return;
    if (chunk.index == 0) p.experts_->begin_walk();
    lane.ahead.emplace(p.experts_->shared(chunk.index == 0, chunk.index + 1 == chunk.of, s.at.cards > 1), 0, d.expert_blocks(), d.experts.count,
                       [&l = lane](const std::function<void(ze_command_list_handle_t)>& f) {
                         l.at->beside([&](void* to) { f(static_cast<ze_command_list_handle_t>(to)); });
                       });
    lane.ahead->begin();
  }

  void mixer() {
    const MixerRoom r(room, s, s.prompt_rows);
    const NormsAt n = NormsAt::of(d);
    const Block& b = block();
    const bool moe = b.feed == Feed::Experts, here = s.sparse_here(b);
    streams.step(c.kernels, launch, rows, at(lane.b.streams), u == 0 ? Streams::Start{c.embed, at(lane.b.ids)} : Streams::Start{},
                 u == 0 ? Streams::Write{} : write(u - 1), read(Mix::ReadMixer, n.mixer, r.in, here ? r.fp8 : nullptr),
                 moe ? read(Mix::ReadExperts, n.experts, at(lane.b.experts_in), nullptr) : Streams::Read{});
    if (lane.ahead) lane.ahead->feed();
    if (b.mixer == Mixer::Delta) delta(r, b.mixer_at);
    else if (here) sparse(r, b.mixer_at);
    cross.send(crossing(u));
  }
  void delta(const MixerRoom& r, uint32_t delta_at) {
    const DeltaProduct g = s.delta();
    const auto memory = c.delta_memory(delta_at);
    const DeltaProduct::Rows kept{r.raw, r.mixed, r.decay};
    const void* const small = w().delta_small.ptr();
    linear(w().delta_in, r.in, r.y, r.slab);
    linear(w().delta_gates, r.in, r.gates, r.slab);
    g.rows(c.kernels, launch, rows, words(), r.y, r.gates, small, memory, kept);
    for (uint32_t i = 0; i < staged.waves.size(); ++i) {
      const Staged::Wave& wave = staged.waves[i];
      g.walk(c.kernels, launch, wave.n, words(), table(wave.runs), nullptr, memory, kept, r.walked);
      g.keep(c.kernels, launch, wave.n, words(), table(wave.runs), nullptr, memory, kept);
      keep(2 * delta_at, i);
      keep(2 * delta_at + 1, i);
    }
    g.gate(c.kernels, launch, rows, r.walked, r.y, small, r.out);
    linear(w().delta_out, r.out, at(lane.b.update), r.slab, Sums::Bf16);
  }
  void sparse(const MixerRoom& r, uint32_t sparse_at) {
    const TokenAttention& a = Dims::kLayer;
    const TokenAttention::Cache cache = c.pool[sparse_at].cache();
    const auto* const small = static_cast<const std::byte*>(w().index_small.ptr());
    linear(w().sparse_in, r.fp8, r.y, r.slab);
    linear(w().index_kw, r.in, r.gates, r.slab);
    streams.index_norm(c.kernels, launch, rows, r.in, small, r.index_in);
    linear(w().index_q, r.index_in, r.index_y, r.slab);
    a.store(c.kernels, launch, rows, words(), c.pages->ptr(), r.y, r.gates, r.index_y, small + IndexSmall::of(d).k_weight, cache,
            {r.q, r.index_q, r.index_w});
    const size_t index = size_t(d.index.heads) * d.index.dim * kBf16, row = size_t(d.q_n()) * kBf16;
    for (const Staged::Turn& t : staged.turns) {
      const TokenAttention::Asked asked{offset(r.q, t.row0 * row), offset(r.index_q, t.row0 * index), offset(r.index_w, size_t(t.row0) * d.index.heads * kF32)};
      a.choose(c.kernels, launch, t.rows, words(t.row0), c.pages->ptr(), table(t.groups), t.n, asked, cache,
               {at(c.step.scores), r.hist, r.counts, r.lists}, staged.stride);
      a.read(c.kernels, launch, t.rows, words(t.row0), c.pages->ptr(), asked.q, r.lists, cache, offset(r.out, t.row0 * row));
    }
    linear(w().sparse_out, r.out, at(lane.b.update), r.slab, Sums::Bf16);
  }

  void experts() {
    const ExpertsRoom r(room, s, s.prompt_rows);
    const ExpertWidths widths = s.experts();
    const LatentExperts form;
    ListRecorder to(list, c.kernels);
    linear(w().router, at(lane.b.experts_in), r.router, r.slab);
    LatentExperts::enter(to, widths, rows, r.router, r.in);
    const ExpertRouter router = LatentExperts::router(widths, rows, r.router, w().bias.ptr(), false);
    to.run(router.bind, args(router.logits, router.bias, r.routes));
    ExpertChunk e;
    e.rows = rows;
    e.widths = widths;
    e.weights = {.table = w().expert_row, .format = &form};
    e.shape = expert_shape(s);
    e.sort = {.binary = "experts_prompt_sort_E" + std::to_string(widths.experts) + "_T" + std::to_string(widths.chosen),
              .lanes = std::min(widths.experts, 256u)};
    e.table = r.table;
    e.listed = e.items();
    e.in = r.in;
    e.routes = r.routes;
    e.inner = r.inner;
    e.out = r.out;
    e.ahead = lane.ahead ? &*lane.ahead : nullptr;
    e.layer = block().feed_at;
    ExpertLayer::chunk(e, to);
    LatentExperts::sum(to, e, at(lane.b.latent));
    cross.send(crossing(u));
  }

  void feed() {
    const FeedRoom r(room, s, s.prompt_rows);
    const NormsAt n = NormsAt::of(d);
    const bool moe = block().feed == Feed::Experts;
    streams.step(c.kernels, launch, rows, at(lane.b.streams), {}, write(moe ? u - 2 : u - 1), read(Mix::ReadFeed, n.feed, nullptr, r.in), {});
    const Slot &up = moe ? w().shared_up : w().dense_up, &down = moe ? w().shared_down : w().dense_down;
    linear(up, r.in, r.inner, r.slab);
    streams.squared_relu(c.kernels, launch, rows, up.N, r.inner, r.inner_in);
    linear(down, r.inner_in, moe ? r.part : at(lane.b.update), r.slab, moe ? Sums::F32 : Sums::Bf16);
    if (moe) {
      ListRecorder to(list, c.kernels);
      cross.arrive(crossing(u - 1));
      LatentExperts::norm(to, s.experts(), rows, at(lane.b.latent), at(lane.b.latent_peer), static_cast<const std::byte*>(w().norms.ptr()) + n.latent, r.latent);
      linear(w().latent_up, offset(r.latent, s.at.first(d.experts.hidden) * kBf16), r.more, r.slab, Sums::F32, d.experts.hidden);
      streams.sum(c.kernels, launch, rows, r.part, r.more, at(lane.b.update));
    }
    cross.send(crossing(u));
  }

  void finish() {
    const EndRoom r(room, s, s.prompt_rows);
    const size_t row = size_t(d.hidden) * kBf16;
    const auto* const last = static_cast<const float*>(c.w.norm.ptr());
    void* const hidden = offset(r.hidden, s.requests * row);
    streams.step(c.kernels, launch, rows, at(lane.b.streams), {}, write(u - 1), {.mix = last + d.hidden, .norm = last, .raw = hidden}, {});
    for (const mqb::prefill::Part& part : chunk.parts)
      if (part.last) list.copy(p.last_rows_->as<std::byte>() + part.request * row, offset(hidden, size_t(part.row0 + part.rows - 1) * row), row);
    if (!s.draft_here()) return;
    // the drafting layer's K and V of the positions in front of the rows'
    const DraftWeights& w = *c.w.draft;
    const auto* const norms = static_cast<const float*>(w.norms.ptr());
    const NormsAt n = NormsAt::of(d);
    const uint32_t pitch = 2 * d.hidden;
    streams.copy(c.kernels, launch, staged.start_n, at(c.state.hidden), r.hidden, table(staged.start));
    streams.plain(c.kernels, launch, rows, {.start = {c.embed, at(lane.b.ids)}, .a = {.norm = norms, .fp8 = r.pair}, .pitch = pitch});
    streams.plain(c.kernels, launch, rows,
                  {.start = {r.hidden, table(staged.hidden)}, .a = {.norm = norms + d.hidden, .fp8 = offset(r.pair, row)}, .pitch = pitch});
    linear(w.fuse, r.pair, r.part, r.slab);
    streams.plain(c.kernels, launch, rows,
                  {.part = r.part, .a = {.norm = static_cast<const std::byte*>(w.block.norms.ptr()) + n.mixer, .raw = r.in, .fp8 = r.fp8}});
    linear(w.block.sparse_in, r.fp8, r.y, r.slab);
    linear(w.block.index_kw, r.in, r.gates, r.slab);
    Dims::kDraftLayer.store(c.kernels, launch, rows, table(staged.behind), c.pages->ptr(), r.y, r.gates, nullptr,
                            static_cast<const std::byte*>(w.block.index_small.ptr()) + IndexSmall::of(d).k_weight, c.pool.back().cache(), {});
    // a request's hidden row at each of its points, then at its last row
    const uint32_t part0 = uint32_t(chunk.parts.data() - p.plan_->parts.data());
    size_t to = 0;
    std::vector<mqb::mnemosyne::CopyPiece> none;
    for (size_t t = 0; t + 1 < p.state_.size(); ++t) to = c.state_piece(p.state_[t], 0, to, none);
    for (const Snap& x : p.snaps_)
      if (x.part >= part0 && x.part < part0 + chunk.parts.size()) {
        const mqb::prefill::Part& part = p.plan_->parts[x.part];
        list.copy(p.image_at(x.image) + to, offset(hidden, size_t(part.row0 + part.rows - 1) * row), row);
      }
    streams.copy(c.kernels, launch, staged.held_n, r.hidden, at(c.state.hidden), table(staged.held));
  }
};

std::vector<mqb::prefill::Unit> Prompt::units(const mqb::prefill::Chunk& chunk) const {
  return unit_facts(c_.s.d, units_, {.rows = chunk.rows, .cards = c_.s.at.cards, .ahead = experts_ != nullptr});
}

bool Prompt::unit(const mqb::prefill::Chunk& chunk, uint32_t unit, At& at) {
  Lane& lane = lane_of(chunk);
  lane.at = &at;
  Walk t{.p = *this, .chunk = chunk, .staged = staged_.at(index(chunk)), .lane = lane, .cross = at, .u = unit};
  if (unit == 0) t.open();
  switch (units_.at(unit).kind) {
    case ChunkUnit::Kind::Mixer: t.mixer(); break;
    case ChunkUnit::Kind::Experts: t.experts(); break;
    case ChunkUnit::Kind::Feed: t.feed(); break;
    case ChunkUnit::Kind::End: t.finish(); break;
  }
  lane.at = nullptr;
  return unit + 1 < units_.size();
}

void Prompt::head(uint32_t request) {
  const Dims& s = c_.s;
  const mqb::blocks::Launch launch{list_};
  RowsLinear{matrix(c_.w.head)}.record(c_.kernels, launch, 1, last_rows_->as<std::byte>() + size_t(request) * s.d.hidden * kBf16, at(c_.step.logits));
  const std::string v = "head_rows_best_V" + std::to_string(s.vocab());
  run(c_.kernels, launch, {v, "head_rows_best_parts", 256, s.vocab() / 1024, 1}, at(c_.step.logits), at(c_.step.best_parts), 0u);
  run(c_.kernels, launch, {v, "head_rows_best_rows", 256, 1, 1}, at(c_.step.best_parts), best_, s.at.rank * s.vocab());
  list_.copy(best_host_, best_, 16);
}

}  // namespace model::mistral5
