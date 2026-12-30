#include "model/qwen38/prompt.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <string>

#include "kernels/kernels.h"
#include "l0/launches.h"
#include "model/qwen38/attn.h"
#include "model/qwen38/linear_l0.h"
#include "model/qwen38/tp_plan.h"
#include "model/settings.h"
#include "mqb/prefill/gdn.h"
#include "mqb/prefill/prefill_chunks.h"

namespace model::q38 {

using mqb::blocks::Control;
using mqb::mnemosyne::kMaxPassParts;
using mqb::prefill::PrefillBackend;

namespace {
// The chunks in flight on `cards` cards: the settings' (prompt.exchange), one on one card.
constexpr uint32_t lanes_of(uint32_t cards) { return cards > 1 ? kQwen38.prompt.exchange.at(cards).lanes : 1; }
constexpr uint32_t kSizedLanes = kTpPrefillChunks;   // model::q38::tp_pf_device_sizes sums so many lanes' buffers
constexpr uint32_t kProjectPad = 255;   // a wide projection reads its rows padded to 256

std::unique_ptr<l0::Mem> device(l0::Context& ctx, size_t bytes, size_t align = 64) {
  return std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, bytes, align);
}

// A state's image: the delta-net state, the ring, the hidden row.
size_t image_bytes(const Share& s) { return s.gdn_bytes() + s.ring_bytes() + s.shape.hidden_row(); }
}  // namespace

Prompt::Prompt(Share& share)
    : share_(share),
      d_(share.shape),
      kc_(share.ctx),
      s_(share.ctx, share.kept.max_len, *d_.card, d_.chunk_rows, d_.max_len),
      sums_int8_(d_.cards > 1 &&
                 Fiber::sums_int8(kQwen38.prompt.exchange, d_.cards, d_.pass == PrefillBackend::L0Int8)),
      sums_({.cards = d_.cards, .width = d_.whole->hidden, .rows = d_.chunk_rows,
             .form = sums_int8_ ? Fiber::Form::Int8 : Fiber::Form::Bf16, .to = mqb::fiber::UbersMeerSums::Type::F32}),
      named_{d_.whole->hidden, d_.chunk_rows, 2 * d_.whole->layers, sums_int8_},
      last_rows_(share.ctx, l0::MemKind::Device, (size_t(d_.requests) + 1) * d_.hidden_row()),
      ends_(d_.requests) {
  l0::Context& ctx = share.ctx;
  const bool shared = d_.cards > 1;
  // The units' fold adds two cards' halves (pf::TpHalves): the one place that says so.
  if (d_.cards > std::size(TpHalves{}.p))
    throw std::invalid_argument("Qwen3.8-27B: the prompt pass folds the halves of two cards, not of " +
                                std::to_string(d_.cards));
  const uint32_t cap = d_.chunk_rows;
  const TpPfDeviceSizes z = tp_pf_device_sizes(*d_.card, cap, d_.step_head);
  for (uint32_t i = 0; i < lanes_of(d_.cards); ++i) {
    Lane& l = lanes_.emplace_back();
    if (shared) {
      if (i > 0) l.resid = device(ctx, z.resid_b, 4096);
      l.own = device(ctx, z.own / kSizedLanes, 4096);
      l.own_b = device(ctx, z.own_b / kSizedLanes, 4096);
      l.land = device(ctx, z.land / kSizedLanes, 4096);
      l.ids = std::make_unique<l0::Mem>(ctx, l0::MemKind::Host, size_t(cap) * 4);
    }
    l.words = std::make_unique<l0::Mem>(ctx, l0::MemKind::Host, kMaxPassParts * (1 + kHeadPasses) * sizeof(Control));
    std::memset(l.words->ptr(), 0, l.words->size());
    if (d_.media) {
      l.positions = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, qwen_vision::RowStage::positions(cap, kMaxPassParts) * 12);
      l.media = std::make_unique<qwen_vision::RowStage>(ctx, cap, kMaxPassParts, d_.whole->hidden);
    }
  }
  if (d_.step_head) {
    normed_ = device(ctx, z.hid);
    if (shared) head_slab_ = device(ctx, z.hslab);
  }
  if (!d_.taps.empty()) {
    sites_ = model::q38::tap_sites(*d_.whole, d_.taps);
    if (!sites_.back().empty())
      throw std::invalid_argument("Qwen3.8-27B: a drafter that taps the last layer's output is not built");
  }
  taps_ = {ctx, taps_of(d_)};
  for (const RequestAt& r : share.requests)
    slots_.push_back({.gdn_state = r.gdn, .conv_ring = r.ring, .pages = d_.pages == Pages::InOrder ? nullptr : r.pages,
                      .positions = d_.table_pages() * mqb::mnemosyne::kKvPage});
  s_.int8_every_chunk = d_.prompt_alike;
  if (d_.kv == mqb::mnemosyne::KvCache::Int8) s_.kv8_raw_buffer();
  s_.pf_split_buffer();
  s_.slab_buffer();
  rewrite_weights();
}

void Prompt::bind(l0::CmdList& list) {
  cx_.emplace(share_.ctx, list);
  if (d_.cards > 1) cx_->set_phase_waits(false);   // a phase's end may wait for a crossing that is not recorded yet
}

// What the products read beside the weights as they were loaded: a||b's dense copy, the SiLU epilogues' table, the int8
// pass's column scales; and in the memory left over the linears' unpacked copies, layer by layer while they fit.
void Prompt::rewrite_weights() {
  mqb::prefill::Context now(share_.ctx);
  const Weights& m = share_.weights;
  const bool i8 = d_.pass == PrefillBackend::L0Int8;
  std::vector<std::pair<mqb::blocks::LinearId, mqb::blocks::Matrix>> int4;   // the layers' in turn
  for (const mqb::blocks::LayerDesc& l : d_.card->layer_descs())
    for (const mqb::blocks::LinearId id : l.kind == mqb::blocks::LayerKind::GDN
                                 ? std::array{mqb::blocks::LinearId::QkvZ, mqb::blocks::LinearId::OutProj, mqb::blocks::LinearId::GateUp, mqb::blocks::LinearId::Down}
                                 : std::array{mqb::blocks::LinearId::GateUp, mqb::blocks::LinearId::Down, mqb::blocks::LinearId::Qkv, mqb::blocks::LinearId::OProj})
      int4.emplace_back(id, m.linear(l.index, id));
  make_route_slabs(now, kc_, s_, m, 0, d_.whole->layers);
  kc_.silu_table(now);
  if (i8) {
    int8_ = std::make_unique<mqb::prefill::Int8State>(share_.ctx, model::q38::prefill_int8_max_k(*d_.card), d_.chunk_rows, true);
    for (const auto& [id, w] : int4) int8_->scales(now, kc_, w);
  }
  size_t left = share_.spare;
  for (const auto& [id, w] : int4) {
    if (!i8 && (id == mqb::blocks::LinearId::GateUp || id == mqb::blocks::LinearId::Down)) continue;
    const size_t bytes = i8 ? mqb::prefill::Int8State::resident_bytes(w.K, w.N) : size_t(w.K) * w.N * 2;
    if (bytes > left) break;
    left -= bytes;
    if (i8)
      int8_->make_resident(now, kc_, w);
    else
      make_resident_l0(now, kc_, s_, w);
  }
  now.wait();
}

size_t Prompt::bytes_of(const Shape& d) {
  const ModelDesc& c = *d.card;
  const bool shared = d.cards > 1;
  const uint32_t lanes = lanes_of(d.cards);
  model::q38::PrefillScratchSizes s = model::q38::PrefillScratchDims::sizes(d.kv_rows(), c, d.chunk_rows);
  const model::q38::PrefillScratchSizes one = model::q38::PrefillScratchDims::sizes(d.max_len, c, d.chunk_rows);
  size_t n = s.eager() + s.slab + one.pf_split + (d.kv == mqb::mnemosyne::KvCache::Int8 ? one.kv8_raw : 0) +
             model::q38::route_slab_bytes(c, 0, c.layers) + (size_t(d.requests) + 1) * d.hidden_row();
  if (d.pass == PrefillBackend::L0Int8) {
    const uint32_t k = model::q38::prefill_int8_max_k(c);
    n += mqb::prefill::int8_scratch_sizes(k, d.chunk_rows).total() + model::q38::int8_scale_bytes(c) +
         mqb::prefill::int8_f32_rows_bytes(k, d.chunk_rows);
  }
  const TpPfDeviceSizes z = tp_pf_device_sizes(c, d.chunk_rows, d.step_head);
  if (shared) n += z.resid_b * (lanes - 1) + (z.own + z.own_b + z.land) / kSizedLanes * lanes + z.hslab;
  n += z.hid;
  n += mqb::speculation::TappedPrompts::bytes(taps_of(d));
  return n;
}

size_t Prompt::bytes() const {
  size_t n = s_.bytes() + s_.lazy_bytes() + s_.resident_bytes() + last_rows_.size();
  if (int8_) n += int8_->bytes() + int8_->resident_bytes();
  const auto add = [&](const std::unique_ptr<l0::Mem>& m) { n += m ? m->size() : 0; };
  for (const Lane& l : lanes_)
    for (const auto* m : {&l.resid, &l.own, &l.own_b, &l.land}) add(*m);
  for (const auto* m : {&normed_, &head_slab_}) add(*m);
  return n + taps_.bytes();
}

mqb::prefill::Room Prompt::room_of(const Shape& d) {
  // an image for the point before each prompt's end, and two for those further back: the end of a system prompt and a
  // block's end. No more points than a chunk has parts beside the most runs.
  constexpr uint32_t kMost = kMaxPassParts - mqb::mnemosyne::kMaxPassRuns;
  const uint32_t requests = std::min(d.requests, mqb::mnemosyne::kMaxPassRuns);
  return {.rows = d.chunk_rows, .requests = requests, .image = true, .images = std::min(requests + 2, kMost)};
}

mqb::speculation::TappedPrompts::Facts Prompt::taps_of(const Shape& d) {
  const auto pass = d.pass == PrefillBackend::L0Int8 ? mqb::prefill::Pass::L0Int8 : mqb::prefill::Pass::L0;
  return {.rows = d.tap_rows(), .window = d.window, .cut = mqb::prefill::cut_of(kQwen38, d.cards, pass, d.prompt_alike),
          .room = room_of(d), .past = kProjectPad};
}

size_t Prompt::image_bytes() const { return room_of(d_).images * q38::image_bytes(share_); }

Prompt::Crossings Prompt::crossings() const {
  if (d_.cards == 1) return {};
  return {named_.units, q38::tp_cross::kGroups};
}

void* Prompt::buffer(uint32_t lane, uint32_t buffer) const {
  const Lane& l = lanes_.at(lane);
  switch (buffer) {
    case q38::tp_cross::kOwn: return l.own->ptr();
    case q38::tp_cross::kOwnB: return l.own_b->ptr();
    case q38::tp_cross::kResid: return resid(l);
    default: return l.land->ptr();
  }
}

// ---- the host's part -------------------------------------------------------------------------------------------------

void Prompt::begin(const mqb::prefill::Plan& plan, std::span<const mqb::prefill::Run> runs) {
  runs_ = runs;
  base_ = mqb::prefill::starts(plan);
  snapshots_.clear();
  ends_.begin(runs);
  taps_.begin(plan);
  stage_walk(plan, 0);
}

void Prompt::walked(const mqb::prefill::Plan& plan, uint32_t walk, uint32_t) {
  if (walk + 1 < plan.walks.size()) stage_walk(plan, walk + 1);
}

void Prompt::end(const mqb::prefill::Plan&, std::span<const uint32_t> rows) {
  for (size_t k = 0; k < runs_.size(); ++k)
    if (runs_[k].last && rows[k] == runs_[k].ids.size()) ends_.put(runs_[k].request, base_[k] + rows[k]);
}

bool Prompt::tails(const mqb::prefill::Plan& plan, uint32_t walk) const {
  const mqb::prefill::Walk w = plan.walks[walk];
  return d_.cards > 1 && (d_.step_head || std::any_of(plan.chunks.begin() + w.chunk0,
                                                      plan.chunks.begin() + w.chunk0 + w.chunks,
                                                      [](const mqb::prefill::Chunk& c) { return c.heads; }));
}

void Prompt::stage_walk(const mqb::prefill::Plan& plan, uint32_t walk) {
  const mqb::prefill::Walk w = plan.walks[walk];
  passes_.clear();
  passes_.resize(w.chunks);
  uint32_t image = 0;
  for (uint32_t h = 0; h < w.chunks; ++h) stage_chunk(plan.chunks[w.chunk0 + h], image);
}

// A chunk's ids, a block of words a part, its image rows, where its taps go and where its snapshot points are kept.
// `image`: the images the walk's chunks before it take.
void Prompt::stage_chunk(const mqb::prefill::Chunk& chunk, uint32_t& image) {
  const Lane& l = lane_of(chunk);
  Pass& p = passes_.at(chunk.index);
  if (d_.cards > 1) p.steps = chunk_units(named_.units, splits(chunk));
  const size_t n = chunk.parts.size();
  if (n > kMaxPassParts) throw std::logic_error("Qwen3.8-27B: a chunk of more parts than its words hold");
  p.media.resize(n), p.taps.resize(n), p.state_at.resize(n), p.image.resize(n);
  if (l.media) l.media->begin(l.positions->as<uint32_t>());
  mqb::prefill::chunk_ids(chunk, runs_, base_, ids(l));
  for (size_t j = 0; j < n; ++j) {
    const mqb::prefill::Part& t = chunk.parts[j];
    Control* const words = l.words->as<Control>() + j;
    words->pos = t.pos;
    words->n_active = t.rows;
    if (l.media) p.media[j] = l.media->stage(share_.requests[t.request].media.get(), t.pos, t.rows, t.row0);
    p.taps[j] = {.dst = taps_.at(chunk, t), .sites = &sites_, .n_taps = uint32_t(d_.taps.size()), .r0 = t.tap0};
    if (t.snap) {
      if (image == images_.size())
        images_.push_back(std::make_unique<l0::Mem>(share_.ctx, l0::MemKind::Host, q38::image_bytes(share_)));
      uint8_t* const to = p.image[j] = images_[image]->as<uint8_t>();
      std::erase_if(snapshots_, [&](const Snapshot& s) { return s.image == image; });
      snapshots_.push_back({t.request, t.pos + t.rows, image++});
      p.state_at[j] = [this, to, &r = share_.requests[t.request]](uint32_t gdn) {
        const size_t state = share_.gdn_bytes() / d_.card->gdn_layers, ring = share_.ring_bytes() / d_.card->gdn_layers;
        cx_->copy(to + gdn * state, r.gdn + gdn * state, state);
        cx_->copy(to + share_.gdn_bytes() + gdn * ring, r.ring + gdn * ring, ring);
      };
    }
    p.runs.push_back({.row0 = t.row0,
                      .rows = t.rows,
                      .pos = t.pos,
                      .ctrl = words,
                      .slot = &slots_[t.request],
                      .taps = p.taps[j].dst ? &p.taps[j] : nullptr,
                      .media = l.media ? &p.media[j] : nullptr,
                      .state_at = t.snap ? &p.state_at[j] : nullptr});
  }
  // One prompt that ends with the chunk's last row needs that row alone of the last halves.
  const auto ends = std::ranges::count_if(chunk.parts, &mqb::prefill::Part::last);
  if (d_.step_head || ends > 1 || (ends == 1 && !chunk.parts.back().last))
    p.last = Pass::Last::Every;
  else if (ends == 1)
    p.last = Pass::Last::HeadRow;
}

uint8_t* Prompt::snapshot(uint32_t request, uint32_t pos) const {
  for (const Snapshot& s : snapshots_)
    if (s.request == request && s.pos == pos) return images_[s.image]->as<uint8_t>();
  return nullptr;
}

// One span over the chunk's images. They are memories of their own, each made when a call first needs it (about 180 MB on
// one card), so a save that reads what lies between two of them is waited for too.
Prompt::Image Prompt::image(const mqb::prefill::Chunk& chunk) const {
  uint8_t *from = nullptr, *to = nullptr;
  for (uint8_t* im : pass_of(chunk).image) {
    if (!im) continue;
    uint8_t* const end = im + images_[0]->size();
    from = from ? std::min(from, im) : im;
    to = std::max(to, end);
  }
  return {from, size_t(to - from)};
}

Prompt::Staged Prompt::staged(const mqb::prefill::Chunk& chunk, const mqb::prefill::Part& part) const {
  const Lane& l = lane_of(chunk);
  const l0::Mem& spent = l.own ? *l.own : s_.partials;
  return taps_.staged(chunk, part, spent.ptr(), spent.size());
}

// ---- the card's part -------------------------------------------------------------------------------------------------

std::vector<mqb::prefill::Unit> Prompt::units(const mqb::prefill::Chunk& chunk) const {
  if (d_.cards == 1) return {mqb::prefill::Unit{}};
  using mqb::blocks::LinearId;
  std::vector<HalfSize> sizes;
  for (const mqb::blocks::LayerDesc& l : d_.card->layer_descs()) {
    const bool delta = l.kind == mqb::blocks::LayerKind::GDN;
    const auto half = [&](LinearId first, LinearId out) {
      const mqb::blocks::Matrix a = share_.weights.linear(l.index, first), b = share_.weights.linear(l.index, out);
      return HalfSize{a.K, a.N, b.K, b.N};
    };
    sizes.push_back(delta ? half(LinearId::QkvZ, LinearId::OutProj) : half(LinearId::Qkv, LinearId::OProj));
    sizes.back().delta = delta, sizes.back().keys = !delta;
    sizes.push_back(half(LinearId::GateUp, LinearId::Down));
  }
  return unit_facts(sizes, {.pos = chunk.parts.front().pos, .rows = chunk.rows,
                            .own = splits(chunk) ? chunk.split.own(0).count : chunk.rows, .hidden = d_.whole->hidden,
                            .sum_bytes = sums_int8_ ? 1u : 2u});
}

bool Prompt::unit(const mqb::prefill::Chunk& chunk, uint32_t unit, At& at) {
  if (const Lane& l = lane_of(chunk); unit == 0 && l.media) l.media->upload(*cx_);
  if (d_.cards > 1) {
    const std::vector<ChunkUnit>& steps = pass_of(chunk).steps;
    cx_->layer(steps.at(unit).half / 2);
    shared_step(chunk, steps[unit], at);
    cx_->layer(l0::Launches::kNone);
    return unit + 1 < steps.size();
  }
  whole_chunk(chunk);
  return false;
}

void Prompt::whole_chunk(const mqb::prefill::Chunk& chunk) {
  model::q38::PersistentBuffers& kept = share_.kept;
  step_pass(*cx_, kc_, s_, share_.weights, kept.max_len, pass_of(chunk).runs, kept.gdn_state, kept.conv_ring,
                kept.kv_k, kept.kv_v, kept.kv_lay, d_.pass, int8_.get());
  norm_parts(chunk);
  if (d_.step_head) head_kv(chunk);
}

TpHalves Prompt::halves(const Lane& l, uint32_t unit) const {
  uint8_t* const landed = l.land->as<uint8_t>() + (unit & 1u) * size_t(d_.chunk_rows) * d_.hidden_row();
  TpHalves h;
  for (uint32_t r = 0; r < d_.cards; ++r) {
    void* const part = r != d_.rank ? landed : sums_int8_ ? l.own->ptr() : l.own_b->ptr();
    h.p[r] = static_cast<const uint8_t*>(sums_.values(part));
    if (sums_int8_) h.s[r] = static_cast<const float*>(sums_.scales(part));
  }
  return h;
}

// Rows [row, row + n) of the card's half as they cross and fold; `fp32`: the unit left them unrounded.
void Prompt::round_half(const Lane& l, uint32_t row, uint32_t n, bool fp32) {
  const size_t H = d_.whole->hidden, at = row * H;
  uint16_t* const half = l.own_b->as<uint16_t>() + at;
  if (fp32) tp_pack(*cx_, kc_, s_, l.own->as<float>() + at, half, n);
  sums_.pack([&](const std::string& binary, const char* entry) -> l0::Kernel& { return kc_(binary, entry); },
             [&](l0::Kernel& k, uint32_t x, uint32_t y) { cx_->launch(k, x, y, 1, {}); }, l.own_b->ptr(), l.own->ptr(),
             {row, n});
}

mqb::fiber::UbersMeerFiber::Crossing Prompt::halves_cross(const mqb::prefill::Chunk& chunk, uint32_t u) const {
  const Pass::Last last = u + 1 == named_.units ? pass_of(chunk).last : Pass::Last::None;
  return named_.halves(u, last == Pass::Last::Every ? Fiber::whole(d_.cards, chunk.rows) : rows_of(chunk),
                       last == Pass::Last::HeadRow);
}

// One step of a layer's mixer or its MLP. The commands behind the products that read a chunk's normed rows need the
// scratch those left (Unit::keeps).
void Prompt::shared_step(const mqb::prefill::Chunk& chunk, const ChunkUnit& step, At& at) {
  const Lane& l = lane_of(chunk);
  const Pass& p = pass_of(chunk);
  const uint32_t u = step.half, C = chunk.rows;
  const bool split = splits(chunk), folds = step.part == ChunkUnit::Part::Fold;
  const TpPart part = !split ? TpPart::Whole : step.part == ChunkUnit::Part::First ? TpPart::First : TpPart::Rest;
  const bool last = u + 1 == named_.units;
  const bool tapped = u % 2 == 0 && !sites_.empty() && !sites_[u / 2].empty();
  TpUnitIo io;
  io.ids = ids(l);
  io.resid = resid(l);
  io.own = l.own->as<float>();
  io.own_b = l.own_b->as<uint16_t>();

  if (split) {
    // the normed rows lie where the unit's half goes behind them
    io.normed = io.own_b;
    io.normed_q = l.own->as<uint8_t>();
    io.normed_s = reinterpret_cast<float*>(io.normed_q + size_t(d_.chunk_rows) * d_.whole->hidden);
  }
  if (u > 0 && (folds || part == TpPart::First)) {
    const Fiber rows = rows_of(chunk);
    // the residual rows a card reads that another folds: the taps', and behind the last fold the head's
    std::vector<Fiber::Copy> read;
    if (tapped)
      for (const mqb::prefill::Part& t : chunk.parts)
        if (t.tap0 < t.rows) read.append_range(rows.rows_to_all({t.row0 + t.tap0, t.rows - t.tap0}));
    if (last && p.last == Pass::Last::Every) read = rows.plan(Fiber::Kind::Finished);
    if (last && p.last == Pass::Last::HeadRow) read = rows.rows_to_all({C - 1, 1});
    const TpNormed n = tp_normed(*d_.card, u, C, d_.pass, s_.int8_every_chunk);
    const Fiber::Crossing normed = named_.normed(u, rows, n.bf16, n.int8), residual = named_.residual(u, std::move(read));
    if (folds) {
      at.arrive(halves_cross(chunk, u - 1));
      io.halves = halves(l, u - 1);
      const Fiber::Rows own = rows.own(d_.rank);
      step_tp_glue(*cx_, kc_, s_, share_.weights, C, u, own.first, own.count, io, d_.pass, int8_.get());
      at.send(normed);
      at.send(residual);
      return;
    }
    at.arrive(normed);
    at.arrive(residual);
  } else if (!split && u > 0) {
    at.arrive(halves_cross(chunk, u - 1));
    io.halves = halves(l, u - 1);
  }

  model::q38::PersistentBuffers& kept = share_.kept;
  step_tp_unit(*cx_, kc_, s_, share_.weights, kept.max_len, p.runs, u, kept.gdn_state, kept.conv_ring, kept.kv_k,
                   kept.kv_v, kept.kv_lay, io, d_.pass, int8_.get(), part);
  if (tapped && part != TpPart::Rest) copy_taps(chunk, u / 2);
  if (part == TpPart::First || (last && p.last == Pass::Last::None)) return;
  const bool head_row = last && p.last == Pass::Last::HeadRow;
  round_half(l, head_row ? C - 1 : 0, head_row ? 1 : C, !tp_half_bf16(C));
  at.send(halves_cross(chunk, u));
}

void Prompt::copy_taps(const mqb::prefill::Chunk& chunk, uint32_t layer) {
  const Pass& p = pass_of(chunk);
  const size_t row = d_.hidden_row();
  for (size_t j = 0; j < chunk.parts.size(); ++j) {
    const mqb::prefill::Part& t = chunk.parts[j];
    if (!p.taps[j].dst) continue;
    for (uint32_t tap : sites_[layer])
      cx_->copy_2d(static_cast<uint8_t*>(p.taps[j].dst) + tap * row, d_.tap_rows().row_bytes(), resid(lane_of(chunk)) + size_t(t.row0 + t.tap0) * row, row,
                   row, t.rows - t.tap0);
  }
}

void Prompt::tail(const mqb::prefill::Chunk& chunk, At& at) {
  if (pass_of(chunk).last == Pass::Last::None) return;
  at.arrive(halves_cross(chunk, named_.units - 1));
  norm_parts(chunk);
  if (d_.step_head) head_kv(chunk);
}

uint16_t* Prompt::normed_of(const mqb::prefill::Part& part, size_t index) const {
  return normed_->as<uint16_t>() + (part.row0 + index) * d_.whole->hidden;
}

// The final norm behind the last fold: with the drafting head every row, else the row of each prompt that ends here.
void Prompt::norm_parts(const mqb::prefill::Chunk& chunk) {
  const Pass& p = pass_of(chunk);
  const Lane& l = lane_of(chunk);
  const Weights& m = share_.weights;
  const size_t H = d_.whole->hidden, row = d_.hidden_row();
  // rows [first, first + n) normed into `to` from its second row on
  const auto norm = [&](uint32_t first, uint32_t n, uint16_t* to) {
    if (d_.cards == 1)
      step_mtp_norm(*cx_, kc_, s_, m, first, n, to);
    else
      step_tp_final(*cx_, kc_, s_, m, halves(l, named_.units - 1).from(first, H), resid(l) + first * row, to, n);
  };
  for (size_t j = 0; j < chunk.parts.size(); ++j) {
    const mqb::prefill::Part& t = chunk.parts[j];
    if (!d_.step_head) {
      if (t.last) norm(t.row0 + t.rows - 1, 1, reinterpret_cast<uint16_t*>(last_row(t.request) - row));
      continue;
    }
    uint8_t* const hidden = share_.requests[t.request].hidden;
    uint16_t* const to = normed_of(t, j);
    const void* const end = to + size_t(t.rows) * H;
    cx_->copy(to, hidden, row);
    norm(t.row0, t.rows, to);
    cx_->copy(hidden, end, row);
    if (p.image[j]) cx_->copy(p.image[j] + share_.gdn_bytes() + share_.ring_bytes(), end, row);
    if (t.last) cx_->copy(last_row(t.request), end, row);
  }
}

// The drafting head's K/V of a chunk's rows, one position behind them. It writes the scratch the norms read.
void Prompt::head_kv(const mqb::prefill::Chunk& chunk) {
  const Lane& l = lane_of(chunk);
  const Weights& m = share_.weights;
  model::q38::MtpBuffers& head = *share_.head;
  const model::q38::KvLayer kv = head.kv_lay.layer(head.kv_k.ptr(), head.kv_v.ptr(), 0);
  for (size_t j = 0; j < chunk.parts.size(); ++j) {
    const mqb::prefill::Part& t = chunk.parts[j];
    const uint32_t rows = mtp_kv_rows(t.pos, t.rows), from = t.pos == 0 ? 0 : t.pos - 1;
    const uint32_t most = d_.cards == 1 ? d_.chunk_rows : tp_mtp_kv_pass(s_);
    Control* const words = l.words->as<Control>() + kMaxPassParts + j * kHeadPasses;
    void* passes[kHeadPasses] = {};
    for (uint32_t q = 0; q * most < rows; ++q) {
      words[q].pos = from + q * most;
      words[q].n_active = std::min(most, rows - q * most);
      passes[q] = words + q;
    }
    const uint32_t* const pages = share_.requests[t.request].pages;
    if (d_.cards == 1)
      step_mtp_kv(*cx_, kc_, s_, m, words, t.pos, t.rows, normed_of(t, j), kv, pages, ids(l) + t.row0, /*normed=*/true);
    else
      step_tp_mtp_kv(*cx_, kc_, s_, m, *d_.whole, passes, *head_slab_, ids(l) + t.row0, t.pos, t.rows,
                         normed_of(t, j), kv, pages);
  }
}

void Prompt::head(uint32_t request) {
  const uint32_t end = ends_.take(request);
  Control* const words = &share_.requests[request].words->step;
  words->pos = end - 1;   // one active row: the argmax leaves pos at the prompt's end
  words->n_active = 1;
  if (d_.cards == 1)
    step_head(*cx_, kc_, s_, share_.weights, words, 0, last_row(request));
  else
    step_tp_head(*cx_, kc_, s_, share_.weights, words, {}, nullptr, share_.head_used(), share_.head_first(),
                     last_row(request));
  cx_->copy(share_.scratch.logits.ptr(), s_.logits.ptr(), size_t(share_.head_rows()) * sizeof(float));
}

}  // namespace model::q38
