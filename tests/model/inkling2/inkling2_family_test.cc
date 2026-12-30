// Inkling 2 Mini's plug-in (src/model/inkling2) on the driver that is not there: no card, only the checkpoint's
// headers (argument 1).
//   - its lists: every number of rows a round asks for, at every number of requests, with and without --deterministic
//   - what plan() says a share takes is what a share allocates, for each number of cards, prompt pass and K/V form at
//     the default and the largest context
//   - a chat's bytes have one layout whatever the cards: what one card's copy saved goes into two cards' as each
//     card's heads, and comes back the same
//   - the whole copy (mqb/engine/copy.h) on one card and two, both prompt passes: a walk whose chunks are split between
//     the cards and whole in turn reads a visit's histories only behind the chunk before it; steps of two requests, what
//     they keep, and then a prompt with a snapshot point
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <span>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "mqb/mnemosyne/mqb_copier.h"
#include "l0/ze_null.h"
#include "model/inkling2/card.h"
#include "model/inkling2/family.h"
#include "mqb/engine/copy.h"
#include "mqb/mnemosyne/kv_form.h"
#include "mqb/loader/checkpoint.h"
#include "mqb/loader/snapshot.h"
#include "model/limits.h"

namespace {
using namespace model;
using inkling2::D;

struct Release {
  explicit Release(std::shared_ptr<const mqb::loader::Checkpoint> c)
      : files(std::move(c)),
        desc(inkling2_desc_from_config(files->config(), mqb::loader::read_json(files->dir() + "hf_quant_config.json"))) {}
  std::shared_ptr<const mqb::loader::Checkpoint> files;
  D desc;
};

// The shares of a copy without their weights' bytes.
std::vector<std::unique_ptr<inkling2::Card>> shares(std::span<l0::Context* const> ctx,
                                                    const Release& checkpoint, const CopyAsk& ask,
                                                    std::span<const CardSeat> seats = {}) {
  std::vector<std::unique_ptr<inkling2::Card>> out;
  const uint32_t cards = uint32_t(ctx.size());
  static std::array<CardSeat::Landing, 2> nowhere{};   // no crossing is recorded here: the landings lead nowhere
  nowhere[0].rows = inkling2::kRows, nowhere[1].rows = inkling2::kStepRows;
  for (uint32_t r = 0; r < cards; ++r)
    out.push_back(std::make_unique<inkling2::Card>(
        *ctx[r], checkpoint.desc, checkpoint.files, ask, seats.empty() ? CardSeat{.rank = r, .cards = cards,
                                      .landings = std::span<const CardSeat::Landing>(nowhere).first(cards > 1 ? 2 : 0)}
                           : seats[r]));
  return out;
}

void lists() {
  for (const uint32_t cards : {1u, 2u})
    for (const uint32_t requests : {1u, 2u, 8u, 8u * cards})
      for (const uint32_t form : {0u, 1u, 2u, 3u}) {
        const bool deterministic = form % 2 != 0, trees = form / 2 != 0;
        const inkling2::Lists l({.max_len = 65536, .requests = requests, .deterministic = deterministic}, cards, true, trees);
        CHECK_EQ(l.rows.size(), l.recipes.size());
        // a list of `rows` rows for `runs` requests that stand at `pos`: 0 runs: a request's own
        const auto has = [&](ListRole role, uint32_t rows, uint32_t runs, uint32_t pos) {
          return std::ranges::any_of(l.rows, [&](const ListRow& r) {
            return r.role == role && r.rows == rows && r.logits && (!deterministic || r.exact) && r.least <= runs &&
                   (runs ? r.most >= runs : r.most == 0) && r.from <= pos && (r.upto == 0 || pos < r.upto);
          });
        };
        for (uint32_t rows = 1; rows <= inkling2::kRows; ++rows)
          for (const uint32_t pos : {0u, 20000u, 40000u, 100000u}) CHECK(has(ListRole::Step, rows, 0, pos));
        for (uint32_t had = 2; had <= inkling2::kRows; ++had)
          for (uint32_t kept = 1; kept <= had; ++kept) CHECK_EQ(l.rows[l.keep_of(had, kept)].kept, kept);
        for (uint32_t rows = 1; rows <= (requests > 1 ? inkling2::kStepRows : inkling2::kRows); ++rows)
          CHECK(has(ListRole::Best, rows, 1, 0));
        // draft trees: 8 and 16 rows of any requests, with the rows' best ids and one list that keeps their paths
        CHECK_EQ(std::ranges::contains(l.rows, ListRole::Tree, &ListRow::role), trees);
        CHECK_EQ(l.keep_tree != UINT32_MAX, trees);
        for (const uint32_t rows : inkling2::kTreeRows)
          for (uint32_t runs = 1; trees && runs <= std::min(requests, rows); ++runs)
            CHECK(has(ListRole::Tree, rows, runs, 0) && has(ListRole::Best, rows, 1, 0));
        if (trees) CHECK(l.recipes[l.keep_tree].tree && l.rows[l.keep_tree].kept == ListRow::kAny);
        if (requests > 1)
          for (uint32_t runs = 1; runs <= requests; ++runs)
            for (uint32_t rows = std::max(2u, runs); rows <= std::min(runs * inkling2::kRows, inkling2::kStepRows); ++rows)
              CHECK(has(ListRole::Step, rows, runs, 0) || (runs > 8 && rows < 9));
        for (const ListRow& r : l.rows) {   // a row nobody asked for would write past its request's pages
          CHECK_EQ(r.whole, r.role == ListRole::Step || r.role == ListRole::Tree);
          CHECK(r.role != ListRole::Step || r.most == 0 || r.least * inkling2::kRows >= r.rows);
        }
      }
}

void plans(std::span<l0::Context* const> two, const Release& checkpoint,
           const CheckpointFacts& facts) {
  const ModelFamily& family = inkling2::family();
  CHECK(family.takes(facts));
  for (const uint32_t cards : {1u, 2u})
    for (const auto& [kv, pass] : {std::pair{KvForm::Bf16, PromptPass::L0}, std::pair{KvForm::Int8, PromptPass::L0},
                                   std::pair{KvForm::Int8, PromptPass::L0Int8}})
      for (const uint32_t max_len : {65536u, family.info().trained_context})
        for (const auto& [requests, trees] :
             {std::pair{1u, false}, std::pair{8 * cards, false}, std::pair{1u, true}, std::pair{8 * cards, true}}) {
          static constexpr std::array<uint32_t, 4> taps{5, 23, 41, 48};
          CopyAsk ask{.max_len = max_len, .requests = requests, .pool_pages = max_len / mqb::mnemosyne::kKvPage + requests,
                      .kv = kv, .pass = pass, .draft_trees = trees};
          if (requests > 1 || trees) ask.taps = {taps, 4096};
          if (max_len == 65536 && !trees) ask.chunk_rows = inkling2::kPromptRowsMost;   // ... and at the widest chunk
          ask = settled(family.info(), ask, cards);
          CHECK_EQ(family.info().limits->by.at(cards).rows_l0, inkling2::kPromptRowsMost);
          const auto made = shares(two.first(cards), checkpoint, ask);
          for (uint32_t r = 0; r < cards; ++r) {
            const FamilyCard::Memory plan = family.plan(facts, ask, r, cards), has = made[r]->memory();
            CHECK_EQ(plan.weights, has.weights);
            CHECK_EQ(plan.kv, has.kv);
            CHECK_EQ(plan.state, has.state);
            CHECK_EQ(plan.scratch, has.scratch);
            CHECK(plan.weights > 0 && plan.kv > 0 && plan.state > 0 && plan.scratch > 0);
          }
          const bool wide = requests > 1 || (trees && inkling2::trees_built({0, cards}, kv == KvForm::Int8));
          CHECK_EQ(family.crossings(ask, cards).landings.size(), size_t(cards == 1 ? 0 : wide ? 2 : 1));
        }
}

using Pieces = std::vector<mqb::mnemosyne::CopyPiece>;
// f(device address, place in the image, bytes) for each run of bytes of a piece.
template <class F>
void runs_of(const mqb::mnemosyne::CopyPiece& p, F&& f) {
  if (p.plain()) return f(p.dev, p.at, p.count * p.row_bytes);
  for (size_t i = 0; i < p.count; ++i) f(p.dev + i * p.dev_step(), p.at + i * p.host_step(), p.row_bytes);
}
void load(const Pieces& pieces, const std::vector<uint8_t>& image) {
  for (const mqb::mnemosyne::CopyPiece& p : pieces)
    runs_of(p, [&](uint8_t* dev, size_t at, size_t n) {
      if (p.zero) return ze_null::write(dev, std::vector<uint8_t>(n, 0).data(), n);
      CHECK(at + n <= image.size());
      ze_null::write(dev, image.data() + at, n);
    });
}
// No byte of the image is written twice, and all are but `none` (a ring's rows before position 0).
std::vector<uint8_t> save(const Pieces& pieces, size_t bytes, size_t none = 0) {
  std::vector<uint8_t> image(bytes, 0);
  std::vector<std::pair<size_t, size_t>> written;
  for (const mqb::mnemosyne::CopyPiece& p : pieces)
    runs_of(p, [&](uint8_t* dev, size_t at, size_t n) {
      CHECK(at + n <= bytes);
      if (!p.zero) ze_null::read(dev, image.data() + at, n);
      written.push_back({at, n});
    });
  std::ranges::sort(written);
  size_t end = 0, sum = 0;
  for (const auto& [at, n] : written) {
    CHECK(at >= end);
    end = at + n, sum += n;
  }
  CHECK_EQ(sum + none, bytes);
  return image;
}
std::vector<uint8_t> noise(size_t bytes) {
  std::vector<uint8_t> v(bytes);
  uint32_t x = 7;
  for (size_t i = 0; i + 4 <= bytes; i += 4) {
    x = x * 1664525u + 1013904223u;
    std::memcpy(v.data() + i, &x, 4);
  }
  return v;
}

// Chats at positions before the ring is full, behind its wrap and on a page's border.
void chats(std::span<l0::Context* const> two, const Release& checkpoint, KvForm kv,
           std::span<const uint32_t> positions) {
  const CopyAsk ask = settled(inkling2::family().info(), {.max_len = 65536, .requests = 2, .pool_pages = 10, .kv = kv}, 1);
  const auto one = shares(two.first(1), checkpoint, ask), pair = shares(two, checkpoint, ask);
  CHECK_EQ(one[0]->state_bytes(), pair[0]->state_bytes());
  CHECK_EQ(one[0]->kv_row_bytes(), pair[1]->kv_row_bytes());
  CHECK_EQ(one[0]->kv_key(), pair[0]->kv_key());
  const auto state = [](const auto& cards, uint32_t request, uint32_t pos, bool load) {
    Pieces out;
    for (const auto& c : cards) c->state_pieces(request, pos, load, false, out);
    return out;
  };
  const auto rows = [](const auto& cards, uint32_t begin, uint32_t end, std::span<const uint32_t> pages, bool load) {
    Pieces out;
    for (const auto& c : cards) c->kv_pieces(begin, end, pages, load, out);
    return out;
  };
  for (const uint32_t pos : positions) {
    // what one card holds after a chat was put there is the chat; the rows before position 0 are none of it
    const inkling2::StateLayout image(checkpoint.desc, inkling2::Part{}, 1);
    const size_t none = image.begin[2] / inkling2::kWindowRows * (inkling2::kWindowRows - std::min(pos, inkling2::kWindowRows));
    load(state(one, 1, pos, true), noise(one[0]->state_bytes()));
    const std::vector<uint8_t> chat = save(state(one, 1, pos, false), one[0]->state_bytes(), none);
    load(state(pair, 0, pos, true), chat);
    CHECK(save(state(pair, 0, pos, false), chat.size(), none) == chat);
    // each card has its heads' part: its rows of the first ring are its columns of one card's
    const Pieces whole = state(one, 1, pos, false), parts = state(pair, 0, pos, false);
    const auto ring = [](const Pieces& p, uint32_t card) {
      return *std::ranges::find_if(p, [&](const mqb::mnemosyne::CopyPiece& c) { return c.card == card && !c.zero; });
    };
    const mqb::mnemosyne::CopyPiece w = ring(whole, 0);
    for (uint32_t r = 0; r < 2; ++r) {
      const mqb::mnemosyne::CopyPiece part = ring(parts, r);
      CHECK_EQ(2 * part.row_bytes, w.row_bytes);
      std::vector<uint8_t> a(part.row_bytes), b(part.row_bytes);
      ze_null::read(part.dev, a.data(), a.size());
      ze_null::read(w.dev + r * part.row_bytes, b.data(), b.size());
      CHECK(a == b);
    }
  }
  const std::array<uint32_t, 3> pages{5, 6, 2}, others{9, 1, 4};
  const uint32_t begin = mqb::mnemosyne::kKvPage / 2, end = 2 * mqb::mnemosyne::kKvPage + 17;
  const size_t bytes = (end - begin) * one[0]->kv_row_bytes();
  const std::vector<uint8_t> chat = noise(bytes);
  load(rows(one, begin, end, pages, true), chat);
  CHECK(save(rows(one, begin, end, pages, false), bytes) == chat);
  load(rows(pair, begin, end, others, true), chat);
  CHECK(save(rows(pair, begin, end, others, false), bytes) == chat);
}

// The family with a copy's weights left unread.
class Unread final : public ModelFamily {
 public:
  explicit Unread(const Release& checkpoint) : checkpoint_(checkpoint) {}
  const FamilyInfo& info() const override { return inkling2::family().info(); }
  bool takes(const CheckpointFacts& c) const override { return inkling2::family().takes(c); }
  CrossingAsk crossings(const CopyAsk& ask, uint32_t cards) const override {
    return inkling2::family().crossings(ask, cards);
  }
  FamilyCard::Memory plan(const CheckpointFacts& c, const CopyAsk& ask, uint32_t rank, uint32_t cards) const override {
    return inkling2::family().plan(c, ask, rank, cards);
  }
  std::vector<std::unique_ptr<FamilyCard>> cards(std::span<l0::Context* const> ctx, const CheckpointFacts&,
                                                 const CopyAsk& ask, std::span<const CardSeat> seats) const override {
    std::vector<std::unique_ptr<FamilyCard>> out;
    for (std::unique_ptr<inkling2::Card>& c : shares(ctx, checkpoint_, ask, seats)) {
      c->loaded();
      out.push_back(std::move(c));
    }
    return out;
  }

 private:
  const Release& checkpoint_;
};

// The launches of `entry` in a card's stream: where each stands, and its arguments.
struct Launched {
  size_t line = 0;
  std::vector<std::string> args{};
  uint32_t number(size_t i) const {   // written as its bytes
    uint32_t v = 0;
    for (size_t b = 0; b < 4; ++b) v |= uint32_t(std::stoul(args.at(i).substr(2 * b, 2), nullptr, 16)) << (8 * b);
    return v;
  }
};
std::vector<Launched> launched(uint32_t card, const std::string& entry) {
  std::vector<Launched> out;
  std::istringstream lines(ze_null::stream(card));
  std::string line;
  for (size_t at = 0; std::getline(lines, line); ++at) {
    if (line.find(":" + entry + " ") == std::string::npos) continue;
    Launched l{.line = at};
    std::istringstream args(line.substr(line.find('[') + 1));
    for (std::string a; args >> a && a.find('=') != std::string::npos;) l.args.push_back(a.substr(a.find('=') + 1));
    out.push_back(std::move(l));
  }
  return out;
}

void copies(std::span<l0::Context* const> ctx, const Release& checkpoint,
            const CheckpointFacts& facts, PromptPass pass) {
  const Unread family(checkpoint);
  const uint32_t cards = uint32_t(ctx.size());
  const bool int8 = pass == PromptPass::L0Int8;
  const CopyAsk ask = settled(family.info(), {.max_len = 8192, .requests = 2, .pool_pages = 16,
                                              .kv = int8 ? KvForm::Int8 : KvForm::Bf16, .pass = pass, .draft_trees = true}, cards);
  mqb::engine::Copy::Prompt prompt = mqb::engine::Copy::prompt_of(*family.info().settings, cards, ask);
  // chunks of 64 rows, which two cards split, and the rest up to a point at every 96 rows, which stays whole
  prompt.cut.rows = {{0, 64}};
  prompt.cut.slack = 0, prompt.cut.block = 32, prompt.cut.grid = 32, prompt.cut.stride = 96, prompt.cut.margin = 0;
  mqb::engine::Copy copy(ctx, family, facts, ask, prompt, {});
  ze_null::clear();
  const std::vector<uint32_t> ids(200, 7), snaps{96, 192};
  const std::vector<uint32_t> starts{0, 64, 96, 160, 192}, rows{64, 32, 64, 32, 8};
  uint32_t stored = 0;
  const mqb::prefill::Run run{.request = 0, .ids = ids, .last = true, .snaps = snaps};
  CHECK(!copy.read({.runs = {&run, 1}, .stored = [&](uint32_t, uint32_t at) { CHECK_EQ(at, snaps.at(stored++)); }}).lost);
  CHECK_EQ(stored, 2u);
  CHECK_EQ(copy.conductor().pos(0), 200u);
  for (uint32_t card = 0; card < cards; ++card) {
    const std::vector<Launched> reads = launched(card, "attention_prep_relative_qkv"),
                                writes = launched(card, "residual_conv_mix_prompt_commit");
    CHECK_EQ(reads.size(), size_t(5 * D::visit_count));
    CHECK_EQ(writes.size(), size_t(5 * D::visit_count));
    // a chunk's launches in the order of its visits: its reads by their position (eight arguments from the end), its
    // writes by their rows, where the chunks of as many rows follow each other
    std::vector<std::vector<size_t>> read(5), write(5);
    for (const Launched& l : reads)
      read.at(size_t(std::ranges::find(starts, l.number(l.args.size() - 8)) - starts.begin())).push_back(l.line);
    for (const Launched& l : writes) {
      size_t c = size_t(std::ranges::find(rows, l.number(5)) - rows.begin());
      while (write.at(c).size() == D::visit_count) c += 2;
      CHECK_EQ(rows.at(c), l.number(5));
      write[c].push_back(l.line);
    }
    for (uint32_t c = 0; c < 5; ++c)
      for (uint32_t v = 0; v < D::visit_count; ++v) {
        CHECK(read[c].at(v) < write[c].at(v));
        if (c > 0) CHECK(write[c - 1][v] < read[c][v]);
      }
  }

  // two requests step in one list, each keeps some of its rows, then one of them reads a prompt over a point
  const std::vector<uint32_t> few(40, 9);
  const mqb::prefill::Run second{.request = 1, .ids = few, .last = true};
  CHECK(!copy.read({.runs = {&second, 1}}).lost);
  mqb::engine::BatchCards& batch = copy.batch();
  const auto& table = batch.facts().lists;
  const auto four =
      std::ranges::find_if(table, [](const mqb::berghain::ListFacts& l) { return l.rows == 4 && l.most == 2; });
  CHECK(four != table.end());
  const std::array<uint32_t, 2> two_rows{0, 0};
  const std::array<mqb::berghain::Run, 2> runs{mqb::berghain::Run{0, two_rows, {}}, mqb::berghain::Run{1, two_rows, {}}};
  ze_null::clear();
  CHECK_EQ(batch.verify(uint32_t(four - table.begin()), runs, {}).size(), size_t(4));
  const std::array<mqb::berghain::Keep, 2> keeps{mqb::berghain::Keep{0, 1, 0, {}}, mqb::berghain::Keep{1, 0, 0, {}}};
  batch.commit(keeps);
  CHECK_EQ(copy.conductor().pos(0), 202u);
  CHECK_EQ(copy.conductor().pos(1), 41u);
  const std::vector<uint32_t> more(100, 11), point{288};
  const mqb::prefill::Run third{.request = 0, .ids = more, .last = true, .snaps = point};
  CHECK(!copy.read({.runs = {&third, 1}}).lost);
  CHECK_EQ(copy.conductor().pos(0), 302u);
  for (uint32_t card = 0; card < cards; ++card) {   // the kept rows' histories are the state the prompt starts from
    const std::vector<Launched> kept = launched(card, "residual_conv_mix_commit"),
                                writes = launched(card, "residual_conv_mix_prompt_commit");
    CHECK_EQ(kept.size(), size_t(1));
    CHECK(kept[0].line < writes.at(0).line);
  }

  // Draft trees of both requests in one list, where the build holds their kernels: every kernel that reads a row's
  // neighbours takes the trees' table, and what is kept rides in front of the next step: the rows of a path that is
  // no chain move, the histories follow the paths.
  const auto trees = std::ranges::find_if(
      table, [](const mqb::berghain::ListFacts& l) { return l.trees && l.rows == inkling2::kStepRows && l.least == 1; });
  CHECK_EQ(trees != table.end(), inkling2::trees_built({0, cards}, int8));
  std::printf("%u card%s, %s pass: draft trees %s\n", cards, cards == 1 ? "" : "s", int8 ? "int8" : "bf16",
              trees != table.end() ? "verified and kept" : "left out, the build has no kernels for them");
  if (trees != table.end()) {
    const std::array<uint32_t, 10> ten{};
    const std::array<uint8_t, 10> branched{0, 0, 0, 1, 2, 2, 4, 5, 6, 8};
    const std::array<uint8_t, 6> line{0, 0, 1, 2, 3, 4};
    const std::array<mqb::berghain::Run, 2> grown{mqb::berghain::Run{0, ten, branched},
                                             mqb::berghain::Run{1, std::span(ten).first(6), line}};
    ze_null::clear();
    CHECK_EQ(batch.verify(uint32_t(trees - table.begin()), grown, {}).size(), size_t(16));
    const std::array<uint8_t, 3> path{2, 4, 6};
    const std::array<uint8_t, 2> chain{1, 2};
    const std::array<mqb::berghain::Keep, 2> stood{mqb::berghain::Keep{0, 3, 0, path}, mqb::berghain::Keep{1, 2, 0, chain}};
    const uint32_t at = copy.conductor().pos(0);
    batch.commit(stood);
    CHECK_EQ(copy.conductor().pos(0), at + 4);
    copy.conductor().settle(0);
    for (uint32_t card = 0; card < cards; ++card) {
      CHECK_EQ(launched(card, "attention_prep_relative_qkv").size(), size_t(D::visit_count));
      CHECK_EQ(launched(card, "residual_conv_mix_commit").size(), size_t(1));
      CHECK(!launched(card, "drafter_tree_move_rows").empty());
    }
  }

  // a request's kept rows ride in front of its next step; where it is reset first they are nobody's: the list would
  // write the old text's histories over the new one's
  for (const bool reset : {false, true}) {
    const auto own = [&](std::span<const uint32_t> ids) {
      const auto l = std::ranges::find_if(table, [&](const mqb::berghain::ListFacts& f) {
        return f.rows == ids.size() && f.most == 1 && f.from == 0;
      });
      CHECK(l != table.end());
      const mqb::berghain::Run run{0, ids, {}};
      (void)batch.verify(uint32_t(l - table.begin()), {&run, 1}, {});
    };
    const std::array<uint32_t, 4> ids{};
    own(ids);
    const mqb::berghain::Keep keep{0, 1, 0, {}};
    batch.commit({&keep, 1});
    if (reset) copy.conductor().reset(0);
    ze_null::clear();
    own(std::span(ids).first(2));
    batch.commit({&keep, 1});
    for (uint32_t card = 0; card < cards; ++card)
      CHECK_EQ(launched(card, "residual_conv_mix_commit").size(), size_t(reset ? 0 : 1));
    copy.conductor().settle(0);
  }
}
}  // namespace

int main(int argc, char** argv) {
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens: a machine's card lock is not asked for
  lists();
  if (argc < 2) {
    std::printf("lists ok; no checkpoint named\n");
    return 77;
  }
  ze_null::cards(2);
  l0::Context first(0), second(first, 1);
  const std::array<l0::Context*, 2> two{&first, &second};
  const Release checkpoint{mqb::loader::Checkpoint::open(mqb::loader::resolve_snapshot(argv[1]))};
  CheckpointFacts facts;
  facts.dir = argv[1];
  facts.model_type = "inkling2_loop";
  plans(two, checkpoint, facts);
  ze_null::whole(true);
  chats(two, checkpoint, KvForm::Bf16, std::array{3u, 4500u});
  chats(two, checkpoint, KvForm::Int8, std::array{4096u});
  ze_null::whole(false);
  for (const uint32_t cards : {1u, 2u})
    for (const PromptPass pass : {PromptPass::L0, PromptPass::L0Int8})
      copies(std::span(two).first(cards), checkpoint, facts, pass);
  std::printf("inkling2_family_test ok\n");
}
