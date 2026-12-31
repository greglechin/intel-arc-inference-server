// The two checkpoints of Mistral 5 Nano a start can read, as released and with the gated delta in int4 for turned rows, by their
// headers alone (checkpoint_files.h); no card. Held here:
//   1. a card's table takes every tensor of each: the int4 one's products lie as int4, its few gates as bf16, all of them
//      stored for turned rows; everything else is the same, slot for slot;
//   2. the plan with every expert on the cards: what int4 frees a card, and that both leave no expert off the cards of 32 GB at
//      64k positions in the pool, for 1, 8 and 16 requests, with the drafting layer and without;
//   3. the starts b70-serve settles on, by default and for the whole trained context, without a drafter, with the
//      drafting layer and with DFlash 2: each reaches the trained context with the image tower's memory set aside on
//      one card too, and the experts and the K/V pool have less there by it;
//   4. a checkpoint in int4 that does not say how its rows are turned, or says it of bf16 weights, is refused.
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "check.h"
#include "model/mistral5/checkpoint_files.h"
#include "model/mistral5/family.h"
#include "model/mistral5/picture.h"
#include "model/mistral5/plan.h"
#include "model/mistral5/tower.h"
#include "mqb/loader/checkpoint.h"
#include "mqb/serve/family_copy.h"
#include "mqb/serve/family_drafter.h"
#include "mqb/serve/memory_plan.h"
#include "mqb/speculation/kinds/dflash/drafter.h"
#include "mqb/speculation/kinds/dflash/forms.h"
#include "mqb/speculation/speculation_engine.h"

namespace {
using namespace model::mistral5;
namespace fs = std::filesystem;
namespace ld = mqb::loader;
using Files = std::shared_ptr<const ld::Checkpoint>;
constexpr uint32_t kCards = 2, kContext = 65536;
constexpr double kCard = 32.53e9;   // what a card of 32 GB offers a start

struct Card {
  Weights w;
  std::unique_ptr<ld::Table> t;
};
Card card(const Files& files, uint32_t rank, bool draft) {
  Card c;
  const Mistral5Desc& d = nano();
  c.t = std::make_unique<ld::Table>(table_of(c.w, d, draft, mqb::experts::whole(d.expert_blocks(), d.experts.count), {rank, kCards}, files));
  return c;
}

void tables(const Files& released, const Files& int4) {
  const Mistral5Desc& d = nano();
  for (uint32_t rank = 0; rank < kCards; ++rank) {
    const Card a = card(released, rank, true), b = card(int4, rank, true);
    CHECK_EQ(a.t->slots().size(), b.t->slots().size());
    size_t freed = 0;
    for (uint32_t l = 0; l < d.blocks.size(); ++l) {
      const BlockWeights &x = a.w.blocks[l], &y = b.w.blocks[l];
      if (d.blocks[l].mixer != Mixer::Delta) continue;
      for (ld::Slot BlockWeights::* const s : {&BlockWeights::delta_in, &BlockWeights::delta_out}) {
        CHECK((x.*s).way.out == ld::Form::Bf16Tiles && (x.*s).hadamard == 0);
        CHECK((y.*s).way.out == ld::Form::Tiles && (y.*s).hadamard == 128);
        CHECK((x.*s).K == (y.*s).K && (x.*s).N == (y.*s).N);
        CHECK_EQ((y.*s).bytes(), size_t((y.*s).K / 64) * ((y.*s).N / 16) * 136 * 4);
        freed += (x.*s).bytes() - (y.*s).bytes();
      }
      CHECK(y.delta_gates.way.out == ld::Form::Bf16Tiles && y.delta_gates.hadamard == 128);
      CHECK_EQ(x.delta_gates.bytes(), y.delta_gates.bytes());
      CHECK_EQ(x.delta_small.bytes(), y.delta_small.bytes());
    }
    CHECK(freed != 0);
    CHECK_EQ(a.t->bytes(ld::Place::Card), b.t->bytes(ld::Place::Card) + freed);
    CHECK_EQ(a.t->bytes(ld::Place::Host), b.t->bytes(ld::Place::Host));
    std::printf("card %u: %.3f GB of weights as released, %.3f GB in int4: %.3f GB less\n", rank, a.t->bytes(ld::Place::Card) / 1e9,
                b.t->bytes(ld::Place::Card) / 1e9, freed / 1e9);
  }
}

// Every expert on the cards beside `kContext` positions of K/V, whatever the requests that share them.
void plans(const Files& released, const Files& int4) {
  const Mistral5Desc& d = nano();
  for (const uint32_t requests : {1u, 8u, 16u})
    for (const bool draft : {false, true}) {
      size_t took[2] = {};
      for (const bool four : {false, true}) {
        const model::CopyAsk ask{.max_len = kContext, .requests = requests, .pool_pages = mqb::mnemosyne::kv_pages(kContext),
                                 .drafter = draft ? mqb::speculation::kMtp : 0, .chunk_rows = 4096, .draft_trees = draft};
        const Model m = model_of(four ? int4 : released, d, ask, kCards);
        CHECK_EQ(m.dims.hadamard, four ? 128u : 0u);
        const size_t room = size_t(kCard - mqb::serve::kDefaultReserveGb * 1e9);
        const std::vector<size_t> bytes(kCards, room);
        const model::AtWidth start = at_width(m, bytes, size_t(100e9));
        CHECK(start.fits && start.whole);   // no expert in host memory
        size_t most = 0;
        for (uint32_t r = 0; r < kCards; ++r) {
          const model::FamilyCard::Memory all = least(m, r);   // the plan, its experts partly named as host memory
          most = std::max(most, all.on_card() + all.host);
          std::printf("%s, %2u requests%s, card %u: %.2f of %.2f GB with every expert; weights %.2f, kv %.2f, state %.2f, scratch %.2f\n",
                      four ? "int4    " : "released", requests, draft ? ", drafts" : "", r, (all.on_card() + all.host) / 1e9, room / 1e9,
                      (all.weights + all.host) / 1e9, all.kv / 1e9, all.state / 1e9, all.scratch / 1e9);
          CHECK(all.on_card() + all.host <= room);
        }
        took[four] = most;
      }
      CHECK(took[1] < took[0]);
    }
}

// The bytes a card's share may take: the least of its plan and what the start leaves it.
std::vector<size_t> room_of(const Model& m, std::span<const size_t> spare) {
  std::vector<size_t> bytes;
  for (uint32_t r = 0; r < kCards; ++r) bytes.push_back(least(m, r).on_card() + spare[r]);
  return bytes;
}

// The model as a start asks it, on a machine with kHost bytes of host memory free, whatever this one has.
constexpr size_t kHost = size_t(100e9);
class Machine final : public model::ModelFamily {
 public:
  explicit Machine(Files files) : files_(std::move(files)) {}
  const model::FamilyInfo& info() const override { return family().info(); }
  bool takes(const model::CheckpointFacts& c) const override { return family().takes(c); }
  model::CrossingAsk crossings(const model::CopyAsk& ask, uint32_t cards) const override {
    return family().crossings(ask, cards);
  }
  PoolGrowth pool_growth(const model::CopyAsk& ask, uint32_t cards) const override {
    return family().pool_growth(ask, cards);
  }
  model::FamilyCard::Memory plan(const model::CheckpointFacts& c, const model::CopyAsk& ask, uint32_t rank,
                                 uint32_t cards) const override {
    return family().plan(c, ask, rank, cards);
  }
  std::shared_ptr<mqb::speculation::Taps> beside(const model::CheckpointFacts& c, const model::CopyAsk& ask,
                                                 uint32_t rank, uint32_t cards,
                                                 mqb::prefill::Room& room) const override {
    return family().beside(c, ask, rank, cards, room);
  }
  model::AtWidth at_width(const model::CheckpointFacts&, const model::CopyAsk& ask,
                          std::span<const size_t> spare) const override {
    const Model m = model_of(files_, nano(), ask, kCards);
    return model::mistral5::at_width(m, room_of(m, spare), kHost);
  }
  std::vector<std::unique_ptr<model::FamilyCard>> cards(std::span<l0::Context* const> ctx,
                                                        const model::CheckpointFacts& c, const model::CopyAsk& ask,
                                                        std::span<const model::CardSeat> seats) const override {
    return family().cards(ctx, c, ask, seats);
  }

 private:
  Files files_;
};

// What a drafter takes of each card. A block drafter's kind answers with its weights at hand and in a build that holds
// its kernels (Kind::fits); the form of this one and the flow around it count the same bytes from its config.json.
std::vector<size_t> drafter_bytes(const mqb::serve::FamilyDrafter& drafter, const model::CheckpointFacts& c,
                                  const model::CopyAsk& ask) {
  namespace dflash = mqb::speculation::dflash;
  if (drafter.path.empty()) return drafter.bytes(family(), c, ask, kCards);
  std::vector<std::shared_ptr<mqb::speculation::Taps>> own;
  std::vector<mqb::speculation::Taps*> taps;
  mqb::prefill::Room room;
  for (uint32_t r = 0; r < kCards; ++r)
    taps.push_back(own.emplace_back(family().beside(c, ask, r, kCards, room)).get());
  const mqb::speculation::Load load = mqb::serve::drafter_load(
      drafter.path, drafter.most, ask.draft_trees,
      mqb::prefill::cut_of(model::kMistral5, kCards, ask.pass, ask.deterministic), room);
  const dflash::DFlashDesc d = dflash::dflash_desc_from_config(ld::read_json(drafter.path + "config.json"));
  const std::vector<dflash::Plan> parts = dflash::rows_form().plan(d, taps, load);
  std::vector<size_t> bytes;
  for (uint32_t r = 0; r < kCards; ++r)
    bytes.push_back(parts[r].bytes + dflash::flow_bytes(d, parts[r].heads, parts[r].places, *taps[r], load));
  return bytes;
}

// The starts of a checkpoint with 1 to 16 requests on two cards of kCard bytes, with the memory of the image tower set
// aside at the largest picture its processor makes and without.
void starts(const Files& files, const char* const name) {
  namespace serve = mqb::serve;
  const Mistral5Desc& d = nano();
  const Machine machine(files);
  const model::FamilyInfo& info = machine.info();
  const model::CheckpointFacts facts{.dir = files->dir()};
  const ProcessorConfig pictures = processor_config(files->dir());
  const uint32_t side = pictures.most_side / pictures.patch, all = d.expert_blocks() * d.experts.count;
  const auto held = tower_memory(tower_desc(files->dir(), *info.settings->media.image), side * side);
  const size_t tower = held.weights + held.scratch, reserve = size_t(serve::kDefaultReserveGb * 1e9);
  const std::vector<std::vector<size_t>> memory(1, std::vector<size_t>(kCards, size_t(kCard)));
  std::printf("%s: the image tower takes %.2f GB of a card\n", name, tower / 1e9);
  struct Start {
    std::array<uint32_t, kCards> experts{};   // on each card for good
    std::array<size_t, kCards> bytes{};       // what these take of it and the pool, with all it may borrow
  };
  for (const char* const spec : {"off", "mtp", "dflash"}) {
    const bool block = std::string_view(spec) == "dflash";
    const serve::FamilyDrafter drafter =
        serve::family_drafter(info, spec, block ? B70_TEST_MODELS "/mistral5_dflash" : "", {});
    const serve::DrafterBytes beside = [&](const model::CopyAsk& ask, uint32_t) {
      return drafter_bytes(drafter, facts, ask);
    };
    const cli::MaxLenArg whole{.is_auto = false, .value = info.trained_context};
    for (const uint32_t requests : {1u, 4u, 8u, 16u})
      for (const cli::MaxLenArg& len : {cli::MaxLenArg{}, whole}) {
        uint32_t on = 0;   // the tower's card
        const auto start = [&](bool images) {
          model::CopyAsk ask{.media = images};
          drafter.into(ask);
          std::vector<size_t> towers(kCards);
          if (images) {
            const std::vector<size_t> left =
                serve::least_left(machine, facts, ask, requests, memory, beside, reserve, len);
            on = uint32_t(std::ranges::max_element(left) - left.begin());
            towers[on] = tower;
          }
          const serve::CopyPlan plan =
              serve::plan_copies(machine, facts, ask, requests, memory, beside, towers, reserve, len)[0];
          CHECK_EQ(plan.ask.max_len, info.trained_context);
          const std::vector<size_t> drafts = beside(plan.ask, kCards);
          const Model m = model_of(files, d, plan.ask, kCards);
          const Settled settled = settle(m, room_of(m, plan.spare), kHost);
          const mqb::experts::Segment loan = segment(m);
          const uint32_t pages = plan.ask.pool_pages + settled.pool.segment * settled.pool.borrow;
          Start s;
          for (uint32_t r = 0; r < kCards; ++r) {
            // the share, what it may put experts and pages in, the drafter, the tower and the bytes kept free
            const size_t share = serve::taken(serve::share_of(machine, facts, plan.ask, r, kCards));
            CHECK_EQ(share + plan.spare[r] + serve::of_card(drafts, r) + towers[r] + reserve, memory[0][r]);
            for (uint32_t l = 0; l < d.expert_blocks(); ++l) s.experts[r] += settled.tier[r].n_vram(l);
            s.bytes[r] = s.experts[r] * mqb::blocks::LatentExperts().bytes(m.dims.experts()).both() +
                         pages * (loan.bytes[r] / loan.pages);
          }
          if (len.is_auto)
            std::printf("%s, --spec %s, %u request%s, %s: a pool of up to %u tokens; %u and %u of %u routed experts on "
                        "the cards, %u in host memory\n", name, spec, requests, requests == 1 ? "" : "s",
                        images ? on == 0 ? "the tower on card 0" : "the tower on card 1" : "no tower",
                        pages * mqb::mnemosyne::kKvPage, s.experts[0], s.experts[1], all,
                        kCards * all - s.experts[0] - s.experts[1]);
          return s;
        };
        const Start plain = start(false), with = start(true);
        CHECK(with.bytes[on] < plain.bytes[on]);
      }
  }
}

std::string refusal(const Files& files) {
  try {
    (void)card(files, 0, false);
  } catch (const std::runtime_error& e) {
    return e.what();
  }
  return "";
}
}  // namespace

int main() {
  const fs::path root = fs::temp_directory_path() / ("mistral5_checkpoints_test." + std::to_string(::getpid()));
  const std::string params = B70_TEST_MODELS "/mistral5/params.json";
  const auto as_released = mistral5_files::tensors(nano(), false), in_int4 = mistral5_files::tensors(nano(), true);
  {
    const Files released = ld::Checkpoint::open(mistral5_files::write(root / "released", params, as_released, false));
    const Files int4 = ld::Checkpoint::open(mistral5_files::write(root / "int4", params, in_int4, true));
    CHECK(mistral5_desc(released->config()) == nano() && mistral5_desc(int4->config()) == nano());
    tables(released, int4);
    plans(released, int4);
    starts(released, "released");
    starts(int4, "int4");

    // int4 weights and not a word on their rows; bf16 weights and a rotation
    const Files silent = ld::Checkpoint::open(mistral5_files::write(root / "silent", params, in_int4, false));
    CHECK(refusal(silent).contains("is int4, and quantization_config.input_rotation does not say"));
    const Files odd = ld::Checkpoint::open(mistral5_files::write(root / "odd", params, as_released, true));
    CHECK(refusal(odd).contains("and holds none"));
  }
  fs::remove_all(root);
  std::puts("mistral5_checkpoints_test OK");
  return 0;
}
