#include "model/qwen4/plan.h"

#include <algorithm>
#include <format>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <tuple>
#include <utility>

#include "common/enum_reflect.h"
#include "kernels/kernels.h"
#include "model/qwen4/layout.h"
#include "model/qwen4/checkpoint.h"
#include "model/flash_next/ngram/reader.h"
#include "model/flash_next/ngram/table.h"
#include "model/qwen4/card.h"
#include "model/qwen4/units.h"
#include "mqb/draft_tree/rows.h"
#include "mqb/experts/profile.h"
#include "mqb/fiber/ubers_meer_fiber.h"
#include "mqb/speculation/speculation_engine.h"
#include "mqb/blocks/kernel_set.h"
#include "mqb/blocks/row_moves.h"
#include "mqb/blocks/top_logits.h"

namespace model::qwen4 {
namespace {
namespace gs = mqb::blocks::gpu_state;

template <class S>
void add(DevicePlan& p, const S& sizes) {
  p.kv += gs::bytes(sizes, gs::Group::Kv);
  p.state += gs::bytes(sizes, gs::Group::State);
  p.scratch += gs::bytes(sizes, gs::Group::Scratch);
}

mqb::experts::Budget budget(const Model& m, const std::array<size_t, kQ4TpCards>& bytes, uint32_t rows) {
  return expert_budget(m.desc, m.placement, shares(m, rows), bytes);
}
bool lends(const Model& m, mqb::experts::Memory memory) { return q4_settings(m.desc).experts->lends(memory); }

// The best ids of a list's first rows are read in the scratch of the buffers its logits lie in.
bool best_fits(const Model& m, uint32_t rows) {
  for (uint32_t r = 0; r < m.cards; ++r) {
    const Qwen4ExpDesc c = m.cards > 1 ? q4_tp_card(m.desc, r) : m.desc;
    const Qwen4ExpDesc& wide = m.head && r + 1 == m.cards ? m.desc : c;
    if (mqb::blocks::TopLogits::variant(c.vocab, c.vocab_used).empty()) return false;
    // a request's own buffers, or the row stage that a list of more rows runs on (a stage is no narrower than they are)
    const uint32_t of = rows <= m.request_rows() ? m.request_rows() : stage_rows(rows);
    if (mqb::blocks::TopLogits::scratch_bytes(c.vocab, rows) > scratch_sizes(wide, m.max_len, of).attn_part) return false;
  }
  return true;
}

uint32_t widest_chunk(const Model& m) {
  const bool bf16_scales = m.ngram && m.ngram->scale() == Q4PleScale::Bf16;
  return pf_widest_built(m.desc, m.placement.tp, bf16_scales, mqb::blocks::KernelSet::built);
}
}  // namespace

Options options_of(const CopyAsk& ask, const Settings& settings) {
  Options o;
  o.host_experts = settings.experts->host;
  o.prompt_rows = ask.chunk_rows;
  o.weights_cache = ask.weights_cache;
  for (const CopyAsk::Option& x : ask.options) {
    if (x.name == "host-experts") {
      const auto v = common::enum_parse<mqb::experts::HostMode>(x.value);
      if (!v) throw std::invalid_argument(std::format("host-experts: '{}' is none of auto, gpu, cpu", x.value));
      o.host_experts = *v;
    } else if (x.name == "n-gram-location") {
      if (x.value != "ssd" && x.value != "ram" && x.value != "auto")
        throw std::invalid_argument(std::format("n-gram-location: '{}' is none of ssd, ram, auto", x.value));
      o.rows_on_drive = x.value != "ram";   // auto: until the start has settled it (mqb/serve/host_table.h)
    }
  }
  return o;
}

uint32_t Model::request_rows() const { return head || trees || cards > 1 ? kWideRows : kDfRows; }
uint32_t Model::tap_rows() const {
  if (!taps) return 0;
  return std::max(request_rows(), lists.stages.empty() ? 0u : lists.stages.back());
}

Lists table_of(const Model& m, const CopyAsk& ask, bool host) {
  return lists_of(m.desc, {.cards = m.cards, .requests = ask.requests, .head = m.head, .draft_most = ask.draft_most,
                           .trees = m.trees,
                           .host_experts = host, .deterministic = ask.deterministic,
                           .best = [&](uint32_t rows) { return best_fits(m, rows); }, .built = mqb::blocks::KernelSet::built});
}

namespace {
// What the checkpoints asked for say of the model, each read once: a start plans dozens of copies until one fits.
struct Read {
  std::map<std::pair<bool, bool>, Qwen4ExpDesc> desc;   // by int8 K/V, int8 prompt pass
  std::shared_ptr<const Q4PleHost> ngram;
};
std::pair<Qwen4ExpDesc, std::shared_ptr<const Q4PleHost>> read(const std::string& dir, bool kv8, bool pf8) {
  static std::mutex mutex;
  static std::map<std::string, Read> all;
  const std::lock_guard lock(mutex);
  Read& r = all[dir];
  auto at = r.desc.find({kv8, pf8});
  if (at == r.desc.end()) at = r.desc.emplace(std::pair{kv8, pf8}, checkpoint_desc(dir, kv8, pf8)).first;
  if (at->second.has_ple() && !r.ngram) r.ngram = std::make_shared<const Q4PleHost>(q4_ple_dir(dir));
  return {at->second, r.ngram};
}
}  // namespace

Model model_of(const CheckpointFacts& checkpoint, const CopyAsk& ask, uint32_t cards) {
  Model m;
  std::tie(m.desc, m.ngram) = read(std::string(checkpoint.dir), ask.kv == KvForm::Int8, ask.pass == PromptPass::L0Int8);
  m.options = options_of(ask, q4_settings(m.desc));
  m.desc.seqs = ask.requests;
  m.desc.pool_pages = ask.pool_pages;
  m.desc.mrope = ask.media;
  m.max_len = ask.max_len;
  m.cards = cards;
  m.cut = mqb::prefill::cut_of(q4_settings(m.desc), cards,
                              m.desc.pf_int8 ? mqb::prefill::Pass::L0Int8 : mqb::prefill::Pass::L0, ask.deterministic);
  m.placement = cards > 1 ? Q4Placement::tp2(m.desc) : Q4Placement::one(m.desc);
  m.head = mqb::speculation::wants_head(ask.drafter);
  m.taps = mqb::speculation::wants_taps(ask.drafter);
  if (m.taps) {
    if (ask.taps.layers.empty() || ask.taps.window == 0)
      throw std::invalid_argument("the drafter names no layers to read, or no positions");
    m.tap_layers.assign(ask.taps.layers.begin(), ask.taps.layers.end());
    m.tap_window = ask.taps.window;
    m.trees = ask.draft_trees && !ask.deterministic && !m.desc.dense() && mqb::blocks::RowMover::built();
  }
  // The plan is made for the table with every shared step. Where experts end up in host memory after the load, a table
  // of fewer lists takes its place (Copy).
  m.lists = table_of(m, ask, false);
  if (m.trees && m.lists.tree_rows() == 0) {   // no build of theirs: chains, on the rows a chain needs
    m.trees = false;
    m.lists = table_of(m, ask, false);
  }
  m.desc.draft_trees = m.trees;
  // A pool that starts below one request's cap: what grows with a request's length comes with the pages.
  if (ask.pool_pages != 0 && ask.pool_pages < mqb::mnemosyne::kv_pages(ask.max_len)) {
    m.desc.pool_long = std::max(m.request_rows(), kWideRows);
    for (const uint32_t rows : m.lists.stages) m.desc.pool_long = std::max(m.desc.pool_long, rows);
  }
  return m;
}

std::vector<DevicePlan> shares(const Model& m, uint32_t prompt_rows) {
  const Qwen4ExpDesc& one = m.desc;
  std::vector<DevicePlan> out;
  for (uint32_t r = 0; r < m.cards; ++r) {
    const Qwen4ExpDesc c = m.cards > 1 ? q4_tp_card(one, r) : one;
    const Q4Placement p = Q4Placement::one(c);
    const bool head = m.head && r + 1 == m.cards;   // the MTP head lies whole on the last card
    DevicePlan x;
    x.device = r;
    x.end = c.layers;
    x.mtp = head;
    x.weights = q4_device_weight_bytes(c, p, 0, true, head && m.cards == 1) +
                (head && m.cards > 1 ? q4_mtp_bytes(one) : 0);
    x.rope = one.pool_long ? 0 : one.rope_table_bytes(m.max_len);   // else the pool's
    // a request: its state, its rows' scratch (the head's card at the head's whole widths), its rows not kept yet
    const Qwen4ExpDesc& wide = head ? one : c;
    const auto rows_of = [&](uint32_t rows) {
      add(x, persistent_sizes(c, p, m.max_len));
      add(x, scratch_sizes(wide, m.max_len, rows));
      add(x, verify_sizes(c, p, rows));
    };
    for (uint32_t q = 0; q < one.seqs; ++q) {
      rows_of(m.request_rows());
      if (head) add(x, mtp_sizes(one, m.max_len, m.request_rows()));
    }
    for (const uint32_t stage : m.lists.stages) rows_of(stage);
    add(x, pool_sizes(c, p, m.max_len, head ? &one : nullptr));
    x.scratch += mqb::speculation::TappedSteps::bytes(m.step_taps());
    if (const uint32_t rows = m.lists.tree_rows())
      x.scratch += tree_states_bytes(c, rows) + size_t(rows) * sizeof(mqb::draft_tree::TreeRow);
    for (const LandingAsk& l : ask_of(one, crossings_of(one, one.seqs, m.head, m.cards)).landings)
      x.link += mqb::fiber::UbersMeerFiber::mailbox_bytes(
          std::array{mqb::fiber::UbersMeerFiber::Box{"", l.rows, l.rows * l.row_bytes, l.counter_bytes, l.own_bytes}}, m.cards);
    x.model = x.weights + x.rope;
    x.decode_state = x.state + x.scratch + x.link;
    x.prefill_scratch = prefill_state(c, m.max_len, prompt_rows);
    x.prefill_scratch += gs::bytes(pf_dev_sizes(one, m.cards, prompt_rows, head));
    x.prefill_scratch += extra_bytes(m, prompt_rows);
    out.push_back(x);
  }
  return out;
}

FamilyCard::Memory least(const Model& m, uint32_t rank) {
  const DevicePlan p = shares(m, kPfC).at(rank);
  const Qwen4ExpDesc c = m.cards > 1 ? q4_tp_card(m.desc, rank) : m.desc;
  FamilyCard::Memory a;
  a.weights = p.model;
  a.kv = p.kv;
  a.state = p.decode_state;
  a.scratch = p.prefill_scratch;
  if (pf_int8_bytes(c, kPfC) != 0) a.int8.push_back(kInt8Mixers);
  if (hc_up_i8_bytes(c, 0, c.layers) != 0) a.int8.push_back(kInt8Residuals);
  if (c.pf_int8 && !c.dense()) a.int8.push_back(kInt8Experts);
  // int8 experts stay on the cards: the host computes int4 blocks only, and reading them over the link is too slow
  if (c.dense() || c.forms.int8()) return a;
  size_t routed = 0;
  for (uint32_t l = 0; l < c.layers; ++l) routed += q4_layer_bytes(c, l).experts();
  const size_t ring = 2 * mqb::experts::ahead_buffer(c.experts, 0, q4_expert_bytes_max(c));
  if (routed > ring) {
    a.weights -= routed - ring;
    a.host = routed - ring;
  }
  return a;
}

namespace {
// A start's experts and its unpacked weights with `bytes` a card, at any width of the prompt scratch. `tables`: the
// n-gram table and the embedding are in host memory already.
struct Filling {
  const Model& m;
  const Qwen4ExpDesc& d = m.desc;
  const std::array<size_t, kQ4TpCards>& bytes;
  size_t host_free;
  const bool two = m.cards > 1;
  std::vector<uint32_t> routed;
  std::string forced;
  Qwen4ExpDesc card = two ? q4_tp_card(d, 0) : d;
  size_t ngram, embedding;
  uint32_t widest = widest_chunk(m);
  std::array<size_t, kQ4TpCards> room = bytes;

  Filling(const Model& model, const std::string& dir, const std::array<size_t, kQ4TpCards>& of, size_t host, bool tables)
      : m(model), bytes(of), host_free(host), routed(mqb::experts::routing_profile(dir, d.layers, d.experts)),
        ngram(m.ngram && !tables ? q4_ple_pinned_bytes(*m.ngram, m.options.rows_on_drive, q4_settings(d).ngram->cache_rows) : 0),
        embedding(tables ? 0 : q4_embed_bytes(d)) {
    forced = mqb::experts::placement_given();
    // The prompt pass's unpacked weights are held off the experts' memory where every expert still fits beside them.
    const std::array<size_t, kQ4TpCards> slabs = resident_slab_bytes(d, m.placement, shares(m, kPfC));
    for (uint32_t r = 0; r < m.cards; ++r) room[r] -= std::min(room[r], slabs[r]);
    if (!mqb::experts::all_held(at(std::min(widest, kPfCWide)))) room = bytes;
  }
  const std::vector<uint32_t>* profile() const { return routed.empty() ? nullptr : &routed; }
  mqb::experts::Tier tier(const mqb::experts::Budget& b, uint32_t rank) const {
    return mqb::experts::fill(b, rank, profile(), forced);
  }
  size_t in_host(const mqb::experts::Budget& b) const {
    size_t n = 0;
    for (uint32_t r = 0; !d.dense() && r < m.cards; ++r) n += host_bytes(tier(b, r), card);
    return n;
  }
  bool host_holds(const mqb::experts::Budget& b) const {
    return mqb::experts::host_fits(ngram + embedding + in_host(b), host_free);
  }
  mqb::experts::Budget at(uint32_t rows) const { return budget(m, room, rows); }
  size_t slabs_left(uint32_t rows) const {
    std::vector<DevicePlan> p = shares(m, rows);
    if (!d.dense()) {
      const mqb::experts::Budget b = at(rows);
      for (uint32_t r = 0; r < m.cards; ++r) {
        std::vector<DevicePlan> one{p[r]};
        apply_tier(one, two ? q4_tp_card(d, r) : d, tier(b, r));
        p[r] = one[0];
      }
    }
    size_t n = 0;
    for (const size_t x : reserve_mixer_slabs(d, m.placement, p, bytes)) n += x;
    for (const size_t x : reserve_hc_slabs(d, m.placement, p, bytes)) n += x;
    return n;
  }
};
}  // namespace

AtWidth at_width(const Model& m, const std::string& dir, const std::array<size_t, kQ4TpCards>& bytes, size_t host_free,
                 uint32_t rows) {
  const Filling f(m, dir, bytes, host_free, false);
  if (rows > f.widest) return {.fits = false};
  const mqb::experts::Budget b = f.at(rows);
  AtWidth w{.fits = f.host_holds(b), .whole = mqb::experts::all_held(b),
            .step_ms = lent_step_ms(m.desc, b, first_len(m.desc, m.max_len), rows, f.profile(),
                                        m.options.host_experts != mqb::experts::HostMode::Gpu),
            .held = f.slabs_left(rows)};
  for (const mqb::experts::Budget::Card& c : b.cards) w.fits = w.fits && c.room.bytes > 0;
  return w;
}

Settled settle(const Model& m, const std::string& dir, const std::array<size_t, kQ4TpCards>& bytes, size_t host_free,
               bool tables) {
  const Qwen4ExpDesc& d = m.desc;
  const Filling f(m, dir, bytes, host_free, tables);
  const bool two = f.two;
  Settled s;
  s.prompt_rows = pf_asked_rows(m.options.prompt_rows, f.widest);
  mqb::experts::Budget b = f.at(s.prompt_rows);
  // The K/V pool may grow into the experts' memory by whole segments, no further than one request at its longest needs,
  // or every request at the length the first pages hold, and host memory can take the experts that leave. Until the pool
  // takes a segment, experts lie in it. Where every expert fits the cards they stay, but for the pages of one request at
  // its longest and pages_first()'s. Int8 experts always stay.
  if (f.forced.empty() && !d.dense() && lends(m, mqb::experts::Memory::Pool)) {
    const mqb::experts::Segment seg = pool_seg(d, two, m.head);
    const uint32_t base = pool_pages(d, m.max_len), cap = mqb::mnemosyne::kv_pages(m.max_len);
    const uint32_t all = std::max({cap, mqb::experts::pages_first(d.seqs, m.max_len), d.seqs * mqb::mnemosyne::kv_pages(first_len(d, m.max_len))});
    const uint32_t first = d.forms.int8() ? 0 : std::max(cap, mqb::experts::pages_first(d.seqs, m.max_len));
    if (const uint32_t n = mqb::experts::loans(b, seg, base, all, first, [&](const mqb::experts::Budget& left) { return f.host_holds(left); })) {
      s.pool_segment = seg.pages;
      s.pool_borrow = n;
      b = mqb::experts::with_segments(b, seg.bytes, n);
    }
  }
  std::vector<DevicePlan> plan = shares(m, s.prompt_rows);
  for (DevicePlan& p : plan) p.kv += b.cards[p.device].segments;
  if (!d.dense()) {
    s.tier = f.tier(b, 0);
    if (two) s.tier1 = f.tier(b, 1);
    if (f.forced.empty() && d.forms.int8() && !(s.tier->all() && (!two || s.tier1->all())))
      throw std::runtime_error(std::format("context {}: not every int8 routed expert fits the cards beside the rest, and "
                                           "int8 experts are not read from host memory; use a shorter context",
                                           m.max_len));
    for (uint32_t r = 0; r < m.cards; ++r) {
      std::vector<DevicePlan> one{plan[r]};
      apply_tier(one, two ? q4_tp_card(d, r) : d, r ? *s.tier1 : *s.tier);
      plan[r] = one[0];
    }
  }
  require_fits(plan, bytes);
  s.mixer_slabs = reserve_mixer_slabs(d, m.placement, plan, bytes);
  s.residual_slabs = reserve_hc_slabs(d, m.placement, plan, bytes);
  s.in_host = f.in_host(b) + f.embedding;
  mqb::experts::check_host_fits(std::array{mqb::experts::Pinned{"the n-gram table", f.ngram},
                                           mqb::experts::Pinned{"the experts that do not fit the cards and the embedding", s.in_host}},
                                host_free);
  return s;
}

HostTable host_table(const Model& m, const std::string& dir, const std::array<size_t, kQ4TpCards>& bytes) {
  if (!m.ngram) return {};
  const size_t cache = q4_settings(m.desc).ngram->cache_rows;
  return {.bytes = q4_ple_pinned_bytes(*m.ngram, false, cache), .on_drive = q4_ple_pinned_bytes(*m.ngram, true, cache),
          .from_drive = m.ngram->scale() == Q4PleScale::Bf16 && !q4_ple_rotational(m.ngram->q_path(0), nullptr),
          .beside = settle(m, dir, bytes, 0).in_host};   // 0: with all the experts that the pool may send there
}

}  // namespace model::qwen4
