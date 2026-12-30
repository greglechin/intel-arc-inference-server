// Mistral 5's table of weights over the release's files, headers only: every tensor is a line's or skipped, on each card of
// two and with the drafting layer and without; the two cards' parts are the whole's; a checkpoint with a tensor less is
// refused by its name. Then a matrix of each number format as a card packs it, value for value the reference's
// (tools/oracle/nemochonk_facts.py --served). Host only. argv: the release, the reference's file (else
// $B70_DATA/oracle-out/nemochonk/served.safetensors). Skips (77) without the first.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>

#include "check.h"
#include "common/bf16.h"
#include "common/expert_fp.h"
#include "model/mistral5/tensors.h"
#include "mqb/loader/snapshot.h"

namespace {
using namespace model::mistral5;
namespace ld = mqb::loader;

struct Card {
  Weights w;
  std::unique_ptr<ld::Table> t;
};
Card card(const Mistral5Desc& d, uint32_t rank, uint32_t cards, bool draft, std::shared_ptr<const ld::Checkpoint> c,
          const mqb::experts::Tier* tier = nullptr) {
  Card out;
  const mqb::experts::Tier all = mqb::experts::whole(d.expert_blocks(), d.experts.count);
  out.t = std::make_unique<ld::Table>(table_of(out.w, d, draft, tier ? *tier : all, {rank, cards}, std::move(c)));
  return out;
}

// The values card `rank` of two multiplies by, held to the reference's: `slot`'s item `item`, parts named in order.
void values(const Card& c, const ld::Slot& slot, uint32_t item, const std::vector<std::string>& parts, const ld::Checkpoint& ref) {
  const ld::Fill* f = nullptr;
  for (const ld::Fill& one : c.t->fills())
    if (one.slot == &slot) f = &one;
  CHECK(f != nullptr);
  std::vector<ld::Source> of;
  for (const ld::Fill::Part& p : f->of_item(item)) {
    ld::Source s = p.shape;
    s.data = c.t->checkpoint().files().data(*p.tensor[0]) + p.at[0];
    if (p.tensor[1]) s.scale = c.t->checkpoint().files().data(*p.tensor[1]) + p.at[1];
    of.push_back(s);
  }
  std::vector<uint8_t> bytes(f->bytes[0]);
  const ld::Job job{.way = f->way, .parts = of, .rows = f->rows, .k0 = f->k0, .K = f->K};
  f->packer->pack(job, 0, f->packer->units(f->K, f->N()), {bytes.data(), nullptr, nullptr});
  const auto word = [&](size_t i) {
    uint32_t v;
    std::memcpy(&v, bytes.data() + i * 4, 4);
    return v;
  };
  size_t wrong = 0;
  for (uint32_t n = 0; n < f->N(); ++n) {
    const ld::Row& row = f->rows[n];
    if (row.part == ld::Row::kZero) continue;
    const ld::TensorInfo& t = ref.files().tensors().at(parts[row.part]);
    const auto* const want = reinterpret_cast<const float*>(ref.files().data(t)) + size_t(row.row) * t.shape[1] + f->k0;
    for (uint32_t k = 0; k < f->K; ++k) {
      float have;
      if (f->way.out == ld::Form::Bf16Tiles) {
        uint16_t v;
        std::memcpy(&v, bytes.data() + ((size_t(n / 16) * f->K + k) * 16 + n % 16) * 2, 2);
        have = common::bf16_to_f32(v);
      } else {
        const common::ExpertFpFormat fp = f->way.fp;
        const uint32_t bits = common::expert_fp_code_bits(fp), words = common::expert_fp_tile_words(fp), per = 32 / bits, at = k % 64;
        const size_t tile = (size_t(n / 16) * (f->K / 64) + k / 64) * words;
        const uint32_t code = (word(tile + at / per * 16 + n % 16) >> (bits * (at % per))) & ((1u << bits) - 1);
        const uint32_t scale = (word(tile + 32 * bits + at / 32 * 4 + n % 16 / 4) >> (8 * (n % 4))) & 255;
        have = common::expert_fp_block_f32(fp, uint8_t(code), uint8_t(scale));
      }
      wrong += have != want[k];
    }
  }
  std::printf("%s: %u x %u, %zu differ\n", parts[0].c_str(), f->N(), f->K, wrong);
  CHECK_EQ(wrong, size_t(0));
}

}  // namespace

int main(int argc, char** argv) {
  std::string dir;
  try {
    dir = ld::resolve_snapshot(argc > 1 ? argv[1] : "");
  } catch (const std::exception& e) {
    std::printf("skipped: %s\n", e.what());
    return 77;
  }
  const auto checkpoint = ld::Checkpoint::open(dir);
  const Mistral5Desc d = mistral5_desc(checkpoint->config());

  const Card one = card(d, 0, 1, false, checkpoint), a = card(d, 0, 2, true, checkpoint), b = card(d, 1, 2, true, checkpoint);
  CHECK(a.w.draft == nullptr && b.w.draft != nullptr);
  // the sizes alone are the sizes with the files
  CHECK_EQ(card(d, 1, 2, true, nullptr).t->bytes(ld::Place::Card), b.t->bytes(ld::Place::Card));
  for (uint32_t k = 0; k < d.blocks.size(); ++k) {
    const BlockWeights &w = one.w.blocks[k], &x = a.w.blocks[k], &y = b.w.blocks[k];
    // cut in two
    for (ld::Slot BlockWeights::* const s :
         {&BlockWeights::delta_in, &BlockWeights::delta_gates, &BlockWeights::delta_out, &BlockWeights::delta_small, &BlockWeights::latent_up,
          &BlockWeights::shared_up, &BlockWeights::shared_down, &BlockWeights::dense_up, &BlockWeights::dense_down, &BlockWeights::expert_up,
          &BlockWeights::expert_down}) {
      CHECK_EQ((x.*s).bytes(), (y.*s).bytes());
      CHECK_EQ((x.*s).bytes() * 2, (w.*s).bytes());
    }
    // on one of them
    for (ld::Slot BlockWeights::* const s : {&BlockWeights::sparse_in, &BlockWeights::sparse_out, &BlockWeights::index_q, &BlockWeights::index_kw,
                                            &BlockWeights::index_small}) {
      CHECK_EQ((x.*s).bytes() + (y.*s).bytes(), (w.*s).bytes());
      CHECK((x.*s).bytes() == 0 || (y.*s).bytes() == 0);
    }
    // whole on both
    for (ld::Slot BlockWeights::* const s : {&BlockWeights::norms, &BlockWeights::mix, &BlockWeights::router, &BlockWeights::bias})
      CHECK((x.*s).bytes() == (w.*s).bytes() && (y.*s).bytes() == (w.*s).bytes());
    if (d.blocks[k].mixer == Mixer::Delta) {
      CHECK_EQ(x.delta_small.bytes(), DeltaSmall::of(d, 2).bytes);
      CHECK(x.delta_in.N == 9216 && x.delta_gates.N == 48 && x.delta_out.K == 768);
    }
    if (d.blocks[k].feed == Feed::Experts) CHECK_EQ(x.expert_up.bytes() + x.expert_down.bytes(), size_t(1671168) * 512);
  }
  std::printf("a card: %zu B, %zu B with the drafting layer; host %zu B\n", a.t->bytes(ld::Place::Card), b.t->bytes(ld::Place::Card),
              a.t->bytes(ld::Place::Host));

  // half the experts in host memory
  mqb::experts::Tier tier = mqb::experts::whole(d.expert_blocks(), d.experts.count);
  for (size_t i = 0; i < tier.vram.size(); i += 2) tier.vram[i] = 0;
  const Card half = card(d, 0, 2, false, checkpoint, &tier);
  CHECK_EQ(half.w.blocks[3].expert_host.bytes(), size_t(1671168) * 256);
  CHECK_EQ(half.t->bytes(ld::Place::Card) + half.w.blocks[3].expert_host.bytes() * d.expert_blocks(), a.t->bytes(ld::Place::Card));

  // a pattern the files do not have
  Mistral5Desc other = d;
  other.blocks[0].feed = Feed::None;
  std::string what;
  try {
    (void)card(other, 0, 2, true, checkpoint);
  } catch (const std::runtime_error& e) {
    what = e.what();
  }
  CHECK(what.contains("layers.1."));

  const char* const data = std::getenv("B70_DATA");
  const std::string served = argc > 2 ? argv[2] : std::string(data ? data : "") + "/oracle-out/nemochonk/served.safetensors";
  if (!std::filesystem::exists(served)) {
    std::printf("mistral5_tensors_test OK, the values not compared: no %s\n", served.c_str());
    return 0;
  }
  // the reference's file lies beside others: a folder of its own is a checkpoint
  const std::filesystem::path only = std::filesystem::temp_directory_path() / ("b70_served." + std::to_string(::getpid()));
  std::filesystem::create_directories(only);
  std::filesystem::create_symlink(std::filesystem::absolute(served), only / "model.safetensors");
  {
    const auto ref = ld::Checkpoint::open(only.string());
    const std::string expert = "layers.5.experts.7.", block = "layers.5.";   // block 3, the first with experts
    for (const Card* c : {&a, &b}) {
      values(*c, c->w.blocks[3].expert_up, 7, {expert + "w1"}, *ref);
      values(*c, c->w.blocks[3].expert_down, 7, {expert + "w2"}, *ref);
      values(*c, c->w.blocks[3].shared_up, 0, {block + "shared_experts.w1"}, *ref);
      values(*c, c->w.blocks[3].shared_down, 0, {block + "shared_experts.w2"}, *ref);
      values(*c, c->w.blocks[3].router, 0, {block + "gate", block + "routed_expert_down_proj"}, *ref);
    }
    values(a, a.w.blocks[3].sparse_in, 0, {block + "attention.wq", block + "attention.wk", block + "attention.wv"}, *ref);
  }
  std::filesystem::remove_all(only);
  std::puts("mistral5_tensors_test OK");
  return 0;
}
