// The forms of block drafter checkpoints whose linears lie in 16-row tiles: every list a copy of 1 to 16 requests asks
// for names kernels the build holds, on every way a drafter lies on one card and on two. A name no build lists ends
// the process, so a start of that many requests would. No card: a checkpoint's config and headers are read, and the
// model beside it is this file's, which only says where its rows and its head lie.
//   dflash_forms_test [<drafter>...]   (repo ids or folders; those of the build's shapes without any). SKIP 77: none is there
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "kernels/cards/kernels.h"
#include "kernels/drafter/kernels.h"
#include "mqb/loader/snapshot.h"
#include "mqb/speculation/kinds/dflash/dflash.h"
#include "model/registry.h"
#include "mqb/speculation/speculation_engine.h"

namespace {
using namespace mqb::speculation;

const uint8_t kSomewhere = 0;   // a place in card memory that nothing reads

// One card of a model that gives the drafter `d` its rows. `first`, `rows`: its share of a head of `vocab` rows.
class Beside final : public Taps {
 public:
  Beside(const dflash::DFlashDesc& d, uint32_t vocab, uint32_t first, uint32_t rows, bool here, uint32_t requests)
      : d_(d), vocab_(vocab), first_(first), rows_(rows), here_(here), requests_(requests) {}
  TapRows rows() const override {
    return {.layers = d_.taps, .slots = uint32_t(d_.taps.size()), .hidden = d_.hidden, .block = 0};
  }
  bool here() const override { return here_; }
  const void* step_taps(const model::ListKey&) const override { return &kSomewhere; }
  uint32_t most_step_rows() const override { return 64; }
  Embedding embedding() const override {
    return {.table = {.data = &kSomewhere, .K = d_.hidden, .N = vocab_ < d_.vocab ? d_.vocab : vocab_, .bits = 16}};
  }
  Head head() const override {
    return {.exact = {.data = &kSomewhere, .scales = &kSomewhere, .K = d_.hidden, .N = rows_, .bits = 8},
            .first = first_, .rows = rows_, .vocab = vocab_, .vocab_used = vocab_};
  }
  const model::CardSeat::Landing* landing(uint32_t rows) const override {
    landing_.rows = kernels::cards::tp_landing_rows(rows);
    return &landing_;
  }
  uint32_t max_len() const override { return 32768; }
  uint32_t requests() const override { return requests_; }

 private:
  const dflash::DFlashDesc& d_;
  const uint32_t vocab_, first_, rows_;
  const bool here_;
  const uint32_t requests_;
  mutable model::CardSeat::Landing landing_{};
};

// The ways a drafter lies on the cards that its build is made for.
enum class Way { One, Halves, Whole, Split };
const char* name(Way w) {
  return w == Way::One ? "one card" : w == Way::Halves ? "in halves" : w == Way::Whole ? "whole on both" : "layers, head";
}

void hold(const std::string& path) {
  const dflash::DFlashDesc d = dflash::dflash_desc_from_config(mqb::loader::read_json(path + "/config.json"));
  const auto built = std::ranges::find_if(kernels::drafter::kTiledBuilds, [&](const kernels::drafter::TiledBuild& b) {
    return b.whole->H == d.hidden && b.whole->M == d.block;
  });
  CHECK(built != std::end(kernels::drafter::kTiledBuilds));
  const Kind& kind = *kind_of(d.dspine() ? kDSpine : kDFlash2);
  const uint32_t vocab = built->head_rows ? built->head_rows : d.vocab;
  const Way two = built->half ? Way::Halves : built->merges ? Way::Whole : Way::Split;
  for (const Way way : {Way::One, two}) {
    const uint32_t cards = way == Way::One ? 1 : 2;
    std::printf("  %-14s", name(way));
    for (uint32_t requests = 1; requests <= 8 * cards; requests *= 2) {
      std::vector<std::unique_ptr<Taps>> own;
      std::vector<Taps*> taps;
      for (uint32_t c = 0; c < cards; ++c) {
        const uint32_t rows = way == Way::Halves ? vocab / 2 : vocab;
        own.push_back(std::make_unique<Beside>(d, vocab, way == Way::Halves ? c * rows : 0, rows,
                                               way != Way::Split || c == 1, requests));
        taps.push_back(own.back().get());
      }
      const Load load{.path = path, .most = d.block - 1, .aside = {.points = requests}};
      std::string why;
      if (!kind.fits(taps, load, &why)) std::printf("%u requests: %s\n", requests, why.c_str()), std::exit(1);
      size_t most = 0;
      for (const size_t bytes : kind.plan(taps, load)) most = std::max(most, bytes);
      std::printf("  %u: %.0f MB", requests, double(most) / 1e6);
    }
    std::printf("\n");
  }
}
}  // namespace

int main(int argc, char** argv) {
  std::vector<std::string> drafters(argv + 1, argv + argc);
  if (drafters.empty())
    drafters = {"z-lab/Qwen3.8-27B-DFlash2", "urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound",
                "urakozz/Qwen3.8-27B-DSpine-b16-W4A16-g64-AutoRound", "urakozz/Inkling-2-Mini-DFlash2-W4A16-g64-AutoRound",
                "incoai/Qwen4-35B-A3B-DFlash2", "urakozz/Qwen4-35B-A3B-DFlash2-W4A16-g64-AutoRound",
                "urakozz/Qwen3.8-Flash-Next-DFlash2-W4A16-g64-AutoRound"};
  uint32_t held = 0;
  for (const std::string& repo : drafters) {
    std::string path;
    try {
      path = mqb::loader::resolve_snapshot(repo);
    } catch (const std::runtime_error& e) {
      std::printf("not there: %s\n", repo.c_str());
      continue;
    }
    std::printf("%s\n", repo.c_str());
    hold(path);
    ++held;
  }
  if (held == 0) return 77;
  std::printf("dflash_forms_test: %u drafters OK\n", held);
  return 0;
}
