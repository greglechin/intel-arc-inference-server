// Muse Glimmer 1.5's plug-in under the components that drive it, on one card and on two, with no card (l0/ze_null.h):
// the card engine and its conductor run its lists, XMXCaesar its prompt units, over the model's real widths and no
// weights. Held here:
//   1. a share's memory is what the plan names before anything is loaded;
//   2. every list of the table runs, one card and two with the same launches in the same order but for the binaries
//      made for a share, and a step of several requests, a tree whose path moves rows, and a chat saved and restored;
//   3. a prompt runs every unit of every chunk, several requests side by side, on both passes: the launches a chunk
//      has, the rows a head reads kept for each request, and the taps handed to a drafter.
//   4. with a drafter's checkpoint (its shapes will do), the lists of the block drafter beside it: each recorded, their
//      memory what the plan names; then rounds with the drafter loaded into the copy.
//   muse15_card_test [folder [drafter]]: what each configuration asked of the cards is left in the folder, a file a
//   step and card.
// Skips (77) where the build holds none of the model's kernels.
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "check.h"
#include "model/settings.h"
#include "l0/ze_null.h"
#include "mqb/speculation/kinds/dflash/dflash.h"
#include "model/muse15/card.h"
#include "model/muse15/family.h"
#include "mqb/loader/snapshot.h"
#include "mqb/engine/copy.h"
#include "mqb/blocks/control.h"
#include "mqb/speculation/dflash/dflash_control.h"
#include "mqb/fiber/ubers_meer_fiber.h"
#include "mqb/speculation/kinds/dflash/forms.h"
#include "mqb/prefill/xmx_caesar.h"

namespace {
using namespace model;
using Fiber = mqb::fiber::UbersMeerFiber;

constexpr uint32_t kLen = 32768, kPages = 64;
std::string out_dir;

struct Config {
  uint32_t cards = 1, requests = 1;
  bool int8_pass = false;
  std::string name() const {
    return std::to_string(cards) + "-r" + std::to_string(requests) + (int8_pass ? "-l0-int8" : "-l0");
  }
};

// The launches of a card's stream since the last ze_null::clear(), by entry.
std::vector<std::string> launches(uint32_t card) {
  std::vector<std::string> out;
  std::istringstream in(ze_null::stream(card));
  for (std::string line; std::getline(in, line);) {
    const size_t at = line.find("launch ");
    if (at == std::string::npos) continue;
    const size_t from = line.find(':', at) + 1;
    out.push_back(line.substr(from, line.find(' ', from) - from));
  }
  return out;
}
size_t count(const std::vector<std::string>& of, const std::string& entry) {
  return size_t(std::ranges::count(of, entry));
}
// An entry that adds the cards' parts of a sum under the name of the one that has the whole.
std::string plain(std::string entry) {
  for (const char* suffix : {"_tp_i8", "_tp"})
    if (entry.ends_with(suffix)) return entry.substr(0, entry.size() - std::string(suffix).size());
  if (entry.starts_with("cards_step_argmax")) return "head_" + entry.substr(sizeof "cards_step_" - 1);
  return entry;
}
// A step's launches as one card and several have them in common: a post-add is one launch where the build holds it at
// a number of cards, else three.
std::vector<std::string> shared(const std::vector<std::string>& of) {
  std::vector<std::string> out;
  for (const std::string& e : of) {
    const std::string p = plain(e);
    if (p == "residual_step_fp32_post_h" || p == "residual_step_fp32_post_norm_quant") continue;
    out.push_back(p == "residual_step_fp32_post_a" ? "residual_step_fp32_post_row" : p);
  }
  return out;
}

// The prompt copy of a copy without a drafter, with the taps of one: what a drafter is handed is noted.
class Tapped final : public mqb::prefill::Copy {
 public:
  explicit Tapped(mqb::engine::PromptCopy& of) : of_(of) {}
  uint32_t cards() const override { return of_.cards(); }
  mqb::prefill::PromptUnits& units(uint32_t card) override { return of_.units(card); }
  Fiber::Exchange& exchange() override { return of_.exchange(); }
  Fiber::Lists& lists() override { return of_.lists(); }
  uint32_t pos(uint32_t request) const override { return of_.pos(request); }
  uint32_t max_len() const override { return of_.max_len(); }
  mqb::prefill::Embedding embedding() const override { return of_.embedding(); }
  const mqb::media_tower::Placed* media(uint32_t request) const override { return of_.media(request); }
  void reserve(uint32_t request, uint32_t to) override { of_.reserve(request, to); }
  void flush(uint32_t request) override { of_.flush(request); }
  uint32_t window() const override { return muse::kDflashRing; }
  void reset_taps(uint32_t) override {}
  void record_taps(uint32_t card, uint32_t request, uint32_t pos, uint32_t n, uint32_t,
                   const mqb::prefill::PromptUnits::Staged& staged) override {
    CHECK(staged.rows && staged.scratch && staged.scratch_bytes > 0);
    if (card == 0) taps[request].push_back({pos, n});
  }
  uint32_t joined_head(uint32_t request) override { return of_.joined_head(request); }
  void image_free(uint32_t card, void* base, size_t bytes) override {
    CHECK(base && bytes > 0);
    ++images;
    of_.image_free(card, base, bytes);
  }
  void storing(uint32_t request, bool image) override { of_.storing(request, image); }
  void stored_wait(uint32_t request) override { of_.stored_wait(request); }
  void lose(uint32_t request) override { of_.lose(request); }
  uint64_t timeout_ns() const override { return of_.timeout_ns(); }
  [[noreturn]] void fail(const std::string& what) override { of_.fail(what); }

  std::map<uint32_t, std::vector<std::pair<uint32_t, uint32_t>>> taps;
  uint32_t images = 0;   // the chunks that asked for a save's end, a card each

 private:
  mqb::engine::PromptCopy& of_;
};

// The model's plug-in with no checkpoint: its weights are never filled.
class Unloaded final : public ModelFamily {
 public:
  const FamilyInfo& info() const override { return muse::kFamily.info(); }
  bool takes(const CheckpointFacts& c) const override { return muse::kFamily.takes(c); }
  CrossingAsk crossings(const CopyAsk& ask, uint32_t cards) const override { return muse::kFamily.crossings(ask, cards); }
  PoolGrowth pool_growth(const CopyAsk& ask, uint32_t cards) const override {
    return muse::kFamily.pool_growth(ask, cards);
  }
  FamilyCard::Memory plan(const CheckpointFacts&, const CopyAsk& ask, uint32_t rank, uint32_t cards) const override {
    return muse::plan(muse15(), nullptr, ask, rank, cards);
  }
  std::vector<std::unique_ptr<FamilyCard>> cards(std::span<l0::Context* const> ctx, const CheckpointFacts&,
                                                 const CopyAsk& ask, std::span<const CardSeat> seats) const override {
    std::vector<std::unique_ptr<FamilyCard>> out;
    for (auto& c : muse::shares(ctx, muse15(), nullptr, ask, seats)) out.push_back(std::move(c));
    return out;
  }
};

// One copy of the model with no weights on `c.cards` cards.
class Copy {
 public:
  explicit Copy(const Config& c) : c_(c) {
    const CopyAsk ask = settled(muse::kFamily.info(), {.max_len = kLen, .requests = c.requests, .pool_pages = kPages,
                                .pass = c.int8_pass ? PromptPass::L0Int8 : PromptPass::L0, .drafter = mqb::speculation::kDFlash2,
                                .draft_trees = true, .taps = {.layers = model::muse::kTaps, .window = 2048}, .deterministic = false}, c.cards);
    ctx_.push_back(std::make_unique<l0::Context>(0u));
    for (uint32_t r = 1; r < c.cards; ++r) ctx_.push_back(std::make_unique<l0::Context>(*ctx_[0], r));
    for (auto& x : ctx_) at.push_back(x.get());
    const mqb::engine::Copy::Prompt cut = mqb::engine::Copy::prompt_of(kMuse15, c.cards, ask);
    copy_ = std::make_unique<mqb::engine::Copy>(at, family_, CheckpointFacts{}, ask, cut, mqb::engine::BatchCards::Prices{});
    conductor = &copy_->conductor();
    for (uint32_t r = 0; r < c.cards; ++r) {
      const FamilyCard::Memory held = share(r).memory(), plan = family_.plan({}, ask, r, c.cards);
      CHECK_EQ(held.weights, plan.weights);
      CHECK_EQ(held.kv, plan.kv);
      CHECK_EQ(held.state, plan.state);
      CHECK_EQ(held.scratch, plan.scratch);
      CHECK_EQ(share(r).state_bytes(), share(0).state_bytes());
    }
    tapped = std::make_unique<Tapped>(copy_->prompt_copy());
    prompt = std::make_unique<mqb::prefill::XMXCaesar>(*tapped, cut.cut, cut.split,
                                              c.int8_pass ? mqb::prefill::Pass::L0Int8 : mqb::prefill::Pass::L0);
  }

  FamilyCard& share(uint32_t r) { return copy_->share(r); }
  mqb::engine::Copy& whole() { return *copy_; }
  mqb::prefill::Read read(const mqb::prefill::Call& call) { return copy_->prompt_copy().read(*prompt, call); }
  // What the cards were asked since the last call, kept in the folder under `step`'s name.
  std::vector<std::vector<std::string>> asked(const std::string& step, bool alike = true) {
    std::vector<std::vector<std::string>> by_card;
    for (uint32_t r = 0; r < c_.cards; ++r) {
      by_card.push_back(launches(r));
      if (!out_dir.empty())
        std::ofstream(out_dir + "/" + c_.name() + "." + step + ".c" + std::to_string(r)) << ze_null::stream(r);
    }
    ze_null::clear();
    for (const auto& l : by_card) CHECK(!alike || l == by_card[0]);   // the model's launches are every card's
    return by_card;
  }

 private:
  Config c_;
  Unloaded family_;
  std::vector<std::unique_ptr<l0::Context>> ctx_;

 public:
  std::vector<l0::Context*> at;

 private:
  std::unique_ptr<mqb::engine::Copy> copy_;

 public:
  mqb::engine::Conductor* conductor = nullptr;
  std::unique_ptr<Tapped> tapped;
  std::unique_ptr<mqb::prefill::XMXCaesar> prompt;
};

uint32_t list_of(FamilyCard& share, ListRole role, uint32_t rows) {
  const auto t = share.lists();
  for (uint32_t i = 0; i < t.size(); ++i)
    if (t[i].role == role && t[i].rows == rows) return i;
  return UINT32_MAX;
}

// Every step of the table; the launches of each, for the comparison of one card with two.
std::map<std::string, std::vector<std::string>> steps(Copy& copy, const Config& c) {
  std::map<std::string, std::vector<std::string>> by_step;
  mqb::engine::Conductor& m = *copy.conductor;
  const std::vector<uint32_t> ids(32, 7);
  const std::vector<std::string> start = copy.asked("start")[0];   // the lists recorded when the copy is made
  for (const ListRow& l : copy.share(0).lists()) {
    if (l.role != ListRole::Step && l.role != ListRole::Tree) continue;
    const uint32_t list = list_of(copy.share(0), l.role, l.rows);
    // as many requests as the list takes, up to four, and a tree of four rows at least; the last run takes the rows left
    const uint32_t each = l.role == ListRole::Tree ? 4 : 1;
    const uint32_t n = std::max(l.least, std::min({l.most, c.requests, l.rows / each, 4u}));
    std::vector<uint8_t> parent(l.rows), path;
    std::vector<mqb::engine::Run> runs;
    std::vector<mqb::engine::Keep> keeps;
    for (uint32_t i = 0; i < n; ++i) {
      const uint32_t rows = std::min(i + 1 < n ? l.rows / n : l.rows - (n - 1) * (l.rows / n), 16u);
      mqb::engine::Run r{.request = i, .ids = std::span(ids).first(rows)};
      if (l.role == ListRole::Tree) {   // a chain with a second child of the pending id as its last row
        for (uint32_t k = 1; k < rows; ++k) parent[k] = uint8_t(k + 1 < rows ? k - 1 : 0);
        r.parent = std::span(parent).first(rows);
        path = {0, uint8_t(rows - 1)};
      }
      runs.push_back(r);
    }
    const bool tree = l.role == ListRole::Tree;
    for (uint32_t i = 0; i < n; ++i)
      keeps.push_back({.request = i, .rows = tree ? 2u : 1u, .next = 9, .path = tree ? std::span<const uint8_t>(path) : std::span<const uint8_t>{}});
    const std::string name = (tree ? "tree" : "step") + std::to_string(l.rows);
    const uint32_t before = m.pos(0);
    CHECK_EQ(m.step(list, runs, list_of(copy.share(0), ListRole::Best, l.rows) != UINT32_MAX).size(),
             size_t(std::accumulate(runs.begin(), runs.end(), size_t(0),
                                    [](size_t a, const mqb::engine::Run& r) { return a + r.ids.size(); })));
    m.keep(keeps);
    CHECK_EQ(m.pos(0), before + (tree ? 2u : 1u));
    std::vector<std::string> step = copy.asked(name)[0];
    if (l.at_start) step.insert(step.begin(), start.begin(), start.end());
    const uint32_t halves = l.rows > 16 ? 2 : 1;
    CHECK_EQ(count(step, "linear_rows_int4_offset"), size_t(4 * 52 + 1));   // a linear takes all the rows of a list
    CHECK_EQ(count(step, "residual_step_fp32_prep"), size_t(52 * halves));
    CHECK_EQ(count(step, "attention_step_fp32_reduce_gate_quant"), size_t(39 * halves));
    CHECK_EQ(count(step, "attention_step_fp32_reduce_gate_h2"), size_t(13 * halves));
    CHECK_EQ(count(step, "embedding_int4_offset_tap_copy"), model::muse::kTaps.size() * halves);
    if (tree) {   // the kept path's rows are moved in front of the next submission
      m.settle(0);
      by_step[name + "-keep"] = copy.asked(name + "-keep")[0];
      CHECK(!by_step[name + "-keep"].empty());
    }
    by_step[name] = step;
    std::vector<float> logits(muse15().vocab);
    m.read_rows(0, 1, logits.data(), logits.size());
    ze_null::clear();
  }
  return by_step;
}

void chat(Copy& copy) {
  mqb::engine::Conductor& m = *copy.conductor;
  const uint32_t pos = m.pos(0);
  std::vector<uint8_t> state(m.state_bytes()), kv(m.kv_bytes(pos));
  m.save_state(0, state.data());
  m.save_kv(0, 0, pos, kv.data());
  m.copier().save_wait();
  m.reset(0);
  CHECK_EQ(m.pos(0), 0u);
  CHECK(m.take_pages(0, pos));
  m.load_state(0, state.data(), pos);
  m.load_kv(0, 0, pos, kv.data());
  CHECK_EQ(m.pos(0), pos);
  m.idle();
  copy.asked("chat");
}

// Memory left over beside the plan: the lossless pass keeps bf16 copies of weights there, in the pool's next segments,
// until the pool's owner borrows the pages; a chunk behind that unpacks again, and one behind the return fills the
// copies anew.
void lending(uint32_t cards) {
  const Unloaded family;
  const uint32_t requests = 8, start = model::muse::kPoolSeg, most = requests * mqb::mnemosyne::kv_pages(kLen);
  const CopyAsk ask = settled(muse::kFamily.info(), {.max_len = kLen, .requests = requests, .pool_pages = start, .deterministic = false}, cards);
  const ModelFamily::PoolGrowth growth = muse::kFamily.pool_growth(ask, cards);
  CHECK(growth.start == 256 && growth.step == 32);
  CHECK_EQ(muse::kFamily.pool_growth({.pass = PromptPass::L0Int8}, cards).step, 0u);
  std::vector<std::unique_ptr<l0::Context>> own;
  std::vector<l0::Context*> at;
  own.push_back(std::make_unique<l0::Context>(0u));
  for (uint32_t r = 1; r < cards; ++r) own.push_back(std::make_unique<l0::Context>(*own[0], r));
  for (auto& x : own) at.push_back(x.get());
  const std::vector<size_t> spare(cards, size_t(3) << 30);
  mqb::engine::Copy copy(at, family, CheckpointFacts{}, ask, mqb::engine::Copy::prompt_of(kMuse15, cards, ask), mqb::engine::BatchCards::Prices{},
                 spare);
  const auto unpacked = [&] {   // the launches that unpack a weight, on the last card, of a prompt read anew
    const std::vector<uint32_t> ids(1500, 5);
    const mqb::prefill::Run r{.request = 0, .ids = ids, .last = true};
    copy.conductor().reset(0);
    ze_null::clear();
    CHECK(!copy.read({.runs = {&r, 1}}).lost);
    return count(launches(cards - 1), "residual_step_fp32_dequant");
  };
  for (uint32_t r = 0; r < cards; ++r) {
    const FamilyCard::Memory held = copy.share(r).memory(), plan = family.plan({}, ask, r, cards);
    CHECK(held.weights > plan.weights && held.weights - plan.weights <= spare[r]);
    CHECK_EQ(held.kv, plan.kv);
    CHECK_EQ(copy.share(r).lends().pages, most - start);
  }
  const uint32_t first = unpacked(), kept = unpacked();
  CHECK(kept < first);   // the second prompt reads copies the first left
  mqb::engine::Conductor& m = copy.conductor();
  const uint32_t loans = (most - start) / growth.step;
  for (uint32_t i = 0; i < loans; ++i) CHECK(m.borrow_pages());
  CHECK(!m.borrow_pages());
  CHECK_EQ(m.pool().total_now(), most);
  CHECK(unpacked() > kept);   // no copy is left in the pages lent
  for (uint32_t q = 1; q < requests; ++q) CHECK(m.take_pages(q, kLen));
  for (uint32_t q = 0; q < requests; ++q) m.reset(q);
  for (uint32_t i = 0; i < loans; ++i) CHECK(m.give_back_pages());
  CHECK_EQ(m.pool().total_now(), start);
  unpacked();   // fills the copies anew
  CHECK_EQ(unpacked(), kept);

  // a context past the pages of the start: held with the loans, refused where the cards have no room for them
  CopyAsk past = ask;
  past.requests = 1, past.pool_pages = growth.start, past.max_len = (growth.start + growth.step) * mqb::mnemosyne::kKvPage;
  const auto made = [&](size_t left) {
    try {
      const std::vector<size_t> room(cards, left);
      mqb::engine::Copy c(at, family, CheckpointFacts{}, past, mqb::engine::Copy::prompt_of(kMuse15, cards, past),
                  mqb::engine::BatchCards::Prices{}, room);
      return c.conductor().borrow_pages() && c.conductor().take_pages(0, past.max_len);
    } catch (const std::invalid_argument&) {
      return false;
    }
  };
  CHECK(made(size_t(3) << 30));
  CHECK(!made(0));
}

// A tree's kept path over the seam of two pages that do not follow each other in the pool: the rows its Keep list moves
// are the ones of the request's own pages.
void seam(Copy& copy) {
  mqb::engine::Conductor& m = *copy.conductor;
  const uint32_t list = list_of(copy.share(0), ListRole::Tree, 8), keep = list_of(copy.share(0), ListRole::Keep, 8);
  if (list == UINT32_MAX || m.requests() < 2) return;
  constexpr uint32_t kPage = mqb::mnemosyne::kKvPage;
  const std::vector<uint32_t> ids(kPage - 3, 5), rows(8, 7);
  m.reset(0);
  m.reset(1);
  CHECK(m.take_pages(1, 1));   // request 1 takes the pool's first page, then the third
  const mqb::prefill::Run first{.request = 0, .ids = ids};
  copy.read({.runs = {&first, 1}});
  CHECK(m.take_pages(1, kPage + 1));
  const std::vector<uint8_t> parent{0, 0, 1, 2, 3, 0, 5, 6}, path{0, 5, 6, 7};   // four rows, the last on the next page
  const mqb::engine::Run run{.request = 0, .ids = rows, .parent = parent};
  m.step(list, {&run, 1});
  const std::vector<uint32_t> pages = m.pool().pages_of(0);
  CHECK(pages.size() == 2 && pages[1] != pages[0] + 1);
  const mqb::engine::Keep kept{.request = 0, .rows = 4, .next = 9, .path = path};
  m.keep({&kept, 1});
  // the table: a kind's count, then its pairs {from, to} in rows' units; the kinds are the rings' rows, the pool's codes,
  // its scales, the taps
  const ListWords w = copy.share(0).words({.list = keep})[0];
  const auto* const codes = static_cast<const uint32_t*>(w.host) + 80;
  CHECK_EQ(codes[0], 3u);
  const auto row = [&](uint32_t p) { return pages[p / kPage] * kPage + p % kPage; };
  const uint32_t pos = kPage - 3, unit = codes[2] / row(pos + 1);
  CHECK(unit >= 1);
  for (uint32_t i = 0; i < 3; ++i) {   // rows 5, 6, 7 to the places 1, 2, 3
    CHECK_EQ(codes[1 + 2 * i], row(pos + 5 + i) * unit);
    CHECK_EQ(codes[2 + 2 * i], row(pos + 1 + i) * unit);
  }
  m.settle(0);
  copy.asked("seam");
}

void prompts(Copy& copy, const Config& c) {
  mqb::engine::Conductor& m = *copy.conductor;
  std::vector<uint32_t> ids(12000, 5);
  const auto read = [&](const std::string& name, std::vector<uint32_t> rows, std::vector<uint32_t> snaps) {
    for (uint32_t q = 0; q < rows.size(); ++q) m.reset(q);
    ze_null::clear();
    copy.tapped->taps.clear();
    std::vector<mqb::prefill::Run> runs;
    for (uint32_t q = 0; q < rows.size(); ++q)
      runs.push_back({.request = q, .ids = std::span(ids).first(rows[q]), .last = true,
                      .snaps = q == 0 ? std::span<const uint32_t>(snaps) : std::span<const uint32_t>{}});
    std::vector<uint32_t> stored;
    const mqb::prefill::Read r = copy.read({.runs = runs, .stored = [&](uint32_t, uint32_t at) { stored.push_back(at); }});
    CHECK(!r.lost && r.rows == rows);
    CHECK(stored == snaps);
    size_t chunks = copy.prompt->last_plan().chunks.size(), parts = 0;
    for (const mqb::prefill::Chunk& h : copy.prompt->last_plan().chunks) {
      uint32_t run = UINT32_MAX;
      for (const mqb::prefill::Part& p : h.parts) parts += std::exchange(run, p.run) != p.run ? 1 : 0;
    }
    const std::vector<std::string> pass = copy.asked(name)[0];
    CHECK_EQ(count(pass, "residual_step_fp32_embed"), chunks);
    CHECK_EQ(count(pass, "residual_step_fp32_kv_widen"), 13 * parts);   // each request's rows with its own caches
    CHECK_EQ(count(pass, "residual_step_fp32_prep") + count(pass, "residual_step_fp32_prep_window"), 52 * parts);
    size_t adds = 0;
    for (const std::string& e : pass)   // over int8 rows a build may hold the sum and the post-add as one launch
      adds += plain(e) == "residual_step_fp32_post_add_quant" || e == "muse_post_add_q_tp_i8" ? 1 : 0;
    CHECK_EQ(adds, 104 * chunks);
    for (uint32_t q = 0; q < rows.size(); ++q) {   // a drafter's window before the prompt's end, whole
      uint32_t end = 0;
      for (const auto& [pos, n] : copy.tapped->taps[q]) end = std::max(end, pos + n);
      CHECK_EQ(end, rows[q]);
      copy.prompt->head(q);
      const std::vector<std::string> head = copy.asked(name + ".head" + std::to_string(q))[0];
      CHECK_EQ(head.size(), size_t(4));
      CHECK_EQ(m.pos(q), rows[q]);
    }
  };
  read("prompt60", {60}, {});
  read("prompt300", {300}, {});
  read("prompt2040", {2040}, {});
  read("prompt12000", {12000}, {});
  copy.tapped->images = 0;
  read("prompt12000-points", {12000}, {4096, 11968});
  CHECK_EQ(copy.tapped->images, c.cards);   // the rows from 10,241 on go over the window before 4,096
  if (c.requests > 1) read("prompts", {600, 1500, 90}, {});
}
// The block drafter's lists beside the model, from a checkpoint of its shapes: every list it names, recorded.
void drafter(Copy& copy, const Config& c, const std::string& path) {
  using namespace mqb::speculation;
  const dflash::DFlashDesc d = dflash::dflash_desc_from_config(mqb::loader::read_json(mqb::loader::resolve_snapshot(path) + "config.json"));
  const dflash::Form& form = dflash::packed4_form();
  const Load load{.path = path};
  std::vector<Taps*> taps;
  for (uint32_t r = 0; r < c.cards; ++r) taps.push_back(&copy.share(r).taps());
  std::string why;
  CHECK(form.fits(d, taps, load, &why));
  const std::vector<CardSeat> own = copy.conductor->seats().add(form.crossings(d, taps, load));
  const auto cards = form.make(copy.at, taps, own, load);
  const std::vector<dflash::Plan> plan = form.plan(d, taps, load);
  ze_null::clear();
  for (uint32_t r = 0; r < c.cards; ++r) {
    dflash::Recorder& rec = *cards[r];
    CHECK_EQ(rec.bytes(), plan[r].bytes);
    CHECK_EQ(rec.heads().heads, d.kv_heads / c.cards);
    l0::Context& ctx = *copy.at[r];
    const auto mem = [&](size_t bytes) { return std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, bytes); };
    const size_t half = size_t(d.layers) * 2048 * rec.heads().heads * d.head_dim * 2;
    std::vector<std::unique_ptr<l0::Mem>> held;
    std::vector<dflash::Ring> rings;
    std::vector<void*> outs, walked;
    for (uint32_t q = 0; q < 16; ++q) {
      for (const size_t bytes : {half, half, sizeof(mqb::speculation::dflash::DFlashDraftOut), sizeof(mqb::blocks::Control)})
        held.push_back(mem(bytes));
      rings.push_back({held[held.size() - 4]->ptr(), held[held.size() - 3]->ptr()});
      outs.push_back(held[held.size() - 2]->ptr());
      walked.push_back(held.back()->ptr());
    }
    const auto table = mem(4096), ids = mem(4096), ctrl = mem(sizeof(mqb::blocks::Control)), dctl = mem(64);
    const auto scratch = mem(8u << 20), rows = mem(size_t(200) * taps[r]->rows().row_bytes());
    for (const dflash::DraftList& l : rec.values().drafts) {
      l0::CmdList list = l0::CmdList::regular(ctx);
      const dflash::Left left = rec.draft({.list = l, .table = table->ptr(), .ids = ids->as<uint32_t>() + 64,
                                           .ctrl = ctrl->ptr(), .dctl = dctl->ptr(), .rings = rings, .out = outs,
                                           .walked = walked}, 0, list);
      CHECK(left.any && left.walked == (r == 0));
      list.close();
    }
    for (const dflash::FollowList& l : rec.values().follows) {
      l0::CmdList list = l0::CmdList::regular(ctx);
      rec.follow({.list = l, .taps = rows->ptr(), .table = table->ptr(), .dctl = dctl->ptr(), .rings = rings}, list);
      list.close();
    }
    l0::CmdList list = l0::CmdList::regular(ctx);
    rec.prompt({.taps = rows->ptr(), .pos = 100, .n = 140, .ring = rings[0], .scratch = scratch->ptr(),
                .scratch_bytes = scratch->size()}, list);
    list.close();
  }
  copy.asked("drafter", /*alike=*/false);   // one card walks
}
// The block drafter's walk in host code (drafter_select): the head of its readout, and drafts that name their request's
// position and their own row. The lone list reads the request's words, a list over several its table: its rows, then
// eight words a block.
bool select_kernel(const ze_null::Launch& l) {
  using Out = mqb::speculation::dflash::DFlashDraftOut;
  const uint32_t blocks = l.groups[0];
  const bool lone = l.ptrs.size() == 8;
  const auto word = [&](uint32_t arg, size_t i) {
    uint32_t v = 0;
    ze_null::read(l.ptr(arg) + 4 * i, &v, 4);
    return v;
  };
  if (!lone) CHECK_EQ(l.ptrs.size(), size_t(6 + 2 * blocks));
  for (uint32_t z = 0; z < blocks; ++z) {
    const size_t at = 4 * blocks + 8 * z;   // {first row, rows, position, drafts, anchor, ...}
    if (!lone && word(0, at + 1) == 0) continue;
    Out o{};
    o.pos = lone ? word(0, offsetof(mqb::blocks::Control, pos) / 4) : word(0, at + 2);
    o.k = lone ? word(1, 0) : word(0, at + 3);
    o.anchor = lone ? word(0, offsetof(mqb::blocks::Control, cur_token) / 4) : word(0, at + 4);
    CHECK(o.k >= 1 && o.k < Out::kWideRows);
    for (uint32_t j = 0; j < o.k; ++j) {
      const bool low = j < Out::kRows;
      const uint32_t i = low ? j : j - Out::kRows;
      (low ? o.ids[i] : o.x_ids[i]) = 1000 + o.pos + j;
      for (uint32_t c = 0; c < Out::kTopK; ++c) {
        (low ? o.cand[i] : o.x_cand[i])[c] = 1000 + o.pos + j + c;
        (low ? o.unary[i] : o.x_unary[i])[c] = (low ? o.scores[i] : o.x_scores[i])[c] = -float(c);
      }
    }
    ze_null::write(l.ptr(lone ? 7 : 6 + blocks + z), &o, sizeof o);
  }
  return true;
}

// Rounds with the drafter loaded into the copy: prompts whose taps fill its rings, drafts for one request and for
// several, steps that keep some of them, and a chat with its rings saved and taken up again.
void rounds(Copy& copy, const Config& c, const std::string& path) {
  mqb::engine::Copy& w = copy.whole();
  mqb::engine::Conductor& m = *copy.conductor;
  mqb::speculation::SpeculationEngine& drafters = w.drafters();
  const uint32_t source = drafters.load(*mqb::speculation::kind_of(mqb::speculation::kDFlash2), {.path = path, .pairs = true, .aside = {.points = 4}});
  const mqb::speculation::Facts& facts = drafters.facts(source);
  CHECK_EQ(facts.most, 15u);
  CHECK_EQ(facts.window, 2048u);
  const std::vector<uint32_t> ids(5000, 5), snaps{2048, 4096, 4928};
  const uint32_t n = std::min(c.requests, 4u);
  std::vector<uint8_t> image(m.state_bytes());
  for (uint32_t q = 0; q < n; ++q) {
    m.reset(q);
    const mqb::prefill::Run r{.request = q, .ids = std::span(ids).first(q == 0 ? 5000 : 40 + q), .last = true,
                     .snaps = q == 0 ? std::span<const uint32_t>(snaps) : std::span<const uint32_t>{}};
    ze_null::clear();
    const mqb::prefill::Read read = w.read({.runs = {&r, 1}, .stored = [&](uint32_t request, uint32_t at) {
      m.save_snapshot(request, at, image.data());
      m.copier().save_wait();
    }});
    CHECK(!read.lost);
    m.set_pending(q, w.prompt().head(q));
    const auto asked = copy.asked("draft-prompt" + std::to_string(q))[0];
    CHECK(count(asked, "drafter_project_wide_ctx_store") > 0);   // every card projects the taps
  }
  for (const auto& [requests, depth] : {std::pair{1u, 15u}, {1u, 3u}, {n, 3u}, {n, 1u}}) {
    std::vector<mqb::speculation::Ask> asks;
    for (uint32_t q = 0; q < requests; ++q)
      asks.push_back({.request = q, .pos = m.pos(q), .anchor = m.pending(q), .depth = depth});
    drafters.draft(source, asks);
    std::vector<std::vector<uint32_t>> rows;
    std::vector<mqb::engine::Run> runs;
    std::vector<mqb::engine::Keep> keeps;
    for (uint32_t q = 0; q < requests; ++q) {
      const mqb::draft_tree::DraftTree o = drafters.offer(source, q);
      CHECK_EQ(o.ids.size(), size_t(depth));
      for (uint32_t j = 0; j < depth; ++j) CHECK_EQ(o.ids[j], 1000 + m.pos(q) + j);
      rows.push_back({m.pending(q)});
      rows.back().append_range(o.ids);
    }
    for (uint32_t q = 0; q < requests; ++q) {
      runs.push_back({.request = q, .ids = rows[q]});
      keeps.push_back({.request = q, .rows = 1 + depth / 2, .next = 9});
    }
    uint32_t list = 16;
    while (list / 2 >= requests * (depth + 1)) list /= 2;
    const uint32_t before = m.pos(0);
    m.step(list_of(copy.share(0), ListRole::Step, list), runs);
    m.keep(keeps);
    m.settle(0);
    CHECK_EQ(m.pos(0), before + 1 + depth / 2);
    copy.asked("round-" + std::to_string(requests) + "-" + std::to_string(depth), /*alike=*/false);
  }
  const uint32_t pos = m.pos(0);
  std::vector<uint8_t> kv(m.kv_bytes(pos));
  m.save_state(0, image.data());
  m.save_kv(0, 0, pos, kv.data());
  m.copier().save_wait();
  m.reset(0);
  CHECK(m.take_pages(0, pos));
  m.load_state(0, image.data(), pos);
  m.load_kv(0, 0, pos, kv.data());
  m.idle();
  CHECK_EQ(m.pos(0), pos);
  copy.asked("draft-chat");
}
}  // namespace

int main(int argc, char** argv) {
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens: a machine's card lock is not asked for
  ze_null::kernel("drafter_select", select_kernel);
  if (argc > 1) out_dir = argv[1];
  if (!muse::Device::built("linear_rows_int4_offset_M8") || !muse::Device::built("residual_step_fp32_M1_W2048_R8192_TP")) {
    std::printf("muse15_card_test: SKIP, the build holds no kernel of the model\n");
    return 77;
  }
  for (const uint32_t requests : {1u, 8u}) {
    std::map<std::string, std::vector<std::string>> one;
    for (const uint32_t cards : {1u, 2u}) {
      const Config c{.cards = cards, .requests = requests};
      Copy copy(c);
      auto by_step = steps(copy, c);
      chat(copy);
      prompts(copy, c);
      seam(copy);
      if (argc > 2) drafter(copy, c, argv[2]), rounds(copy, c, argv[2]);
      for (auto& [name, l] : by_step) l = shared(l);
      if (cards == 1) one = std::move(by_step);
      else
        for (const auto& [name, l] : by_step) {
          if (l == one[name]) continue;
          const auto [a, b] = std::ranges::mismatch(one[name], l);
          std::fprintf(stderr, "%s: one card %zu launches, two %zu; launch %zu is %s and %s\n", name.c_str(),
                       one[name].size(), l.size(), size_t(b - l.begin()), a == one[name].end() ? "none" : a->c_str(),
                       b == l.end() ? "none" : b->c_str());
          return 1;
        }
    }
  }
  for (const uint32_t cards : {1u, 2u}) {
    const Config c{.cards = cards, .requests = 8, .int8_pass = true};
    Copy copy(c);
    ze_null::clear();
    prompts(copy, c);
  }
  for (uint32_t cards : {1u, 2u}) lending(cards);
  std::printf("muse15_card_test: steps, keeps, a chat and prompts on one card and two\n");
  return 0;
}
