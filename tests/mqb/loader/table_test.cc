// A small model's table over a checkpoint written here, loaded on the driver that is not there: every tensor of the file
// in one place on one card, each once over two; the same bytes from a cache's miss and its hit; a tensor nobody names and
// one that is not there refused by name; a buffer computed from tensors reads those its line names and no other.
#include <unistd.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "l0/ze_null.h"
#include "safetensors_writer.h"
#include "mqb/loader/filled.h"
#include "mqb/loader/load.h"

namespace fs = std::filesystem;
namespace ld = mqb::loader;
using safetensors_writer::Tensors;

namespace {
constexpr uint32_t kHidden = 256, kInter = 64, kExperts = 6;

struct Shape {
  uint32_t layer = 0;
};
struct Layer {
  ld::Slot qk, down, small, experts, mirror;
};
struct Model {
  ld::Slot embed, rope;
};
constexpr ld::Way kInt4[] = {{.in = ld::Encoding::Gptq, .out = ld::Form::Columns}};
constexpr ld::Way kTiles[] = {{.in = ld::Encoding::Gptq, .out = ld::Form::Tiles}};
constexpr ld::Way kNorm[] = {{.in = ld::Encoding::Plain, .out = ld::Form::F32, .making = ld::Making::OnePlusW}};
constexpr ld::Way kRaw[] = {{.in = ld::Encoding::Plain, .out = ld::Form::Raw}};
constexpr std::array kLayer = std::to_array<ld::Line<Layer, Shape>>({
    {.to = &Layer::qk, .from = "layers.{l}.q_proj|k_proj", .ways = kInt4, .split = ld::Split::Outputs,
     .dims = [](const Shape&) { return ld::Dims{.K = kHidden, .N = {64, 32}}; }},
    {.to = &Layer::down, .from = "layers.{l}.down", .ways = kInt4, .split = ld::Split::Inputs,
     .dims = [](const Shape&) { return ld::Dims{.K = 128, .N = {kHidden}}; }},
    {.to = &Layer::small, .from = "layers.{l}.norm", .ways = kNorm,
     .dims = [](const Shape&) { return ld::Dims{.K = kHidden, .N = {1}}; }},
    {.to = &Layer::small, .behind = true, .from = "layers.{l}.bias", .ways = kRaw,
     .dims = [](const Shape&) { return ld::Dims{.K = 1, .N = {8}}; }},
    {.to = &Layer::experts, .from = "layers.{l}.experts.{e}.gate|up", .ways = kTiles, .fuse = ld::Fuse::Turns16,
     .dims = [](const Shape&) { return ld::Dims{.K = kHidden, .N = {kInter, kInter}, .items = kExperts}; }, .aside = &Layer::mirror},
});
constexpr std::array kModel = std::to_array<ld::Line<Model, Shape>>({
    {.to = &Model::embed, .from = "embed", .ways = kRaw, .dims = [](const Shape&) { return ld::Dims{.K = kHidden, .N = {512}}; }},
    {.to = &Model::rope, .bytes_of = [](const Shape&) { return size_t(4096); },
     .made = [](const Shape&, const ld::Named&, std::span<std::byte> to) { std::ranges::fill(to, std::byte{7}); }},
});
static_assert(ld::filled(kLayer, "table_test.cc").ok);
static_assert(ld::filled(kModel, "table_test.cc").ok);
constexpr std::array kShort = std::to_array<ld::Line<Layer, Shape>>({kLayer[0]});
static_assert(ld::filled(kShort, "table_test.cc").error.view() == "table_test.cc: 'Layer::down' has no line");

std::vector<uint8_t> random_bytes(size_t n) {
  static std::mt19937 rng(3);
  std::vector<uint8_t> b(n);
  for (uint8_t& x : b) x = uint8_t(rng() & 0x3F);   // no scale that is no number
  return b;
}
Tensors tensors() {
  Tensors t;
  const auto int4 = [&](const std::string& name, uint64_t K, uint64_t N) {
    t[name + ".qweight"] = {"I32", {K / 8, N}, random_bytes(K / 8 * N * 4)};
    t[name + ".scales"] = {"F16", {K / 64, N}, random_bytes(K / 64 * N * 2)};
    t[name + ".qzeros"] = {"I32", {K / 64, N / 8}, std::vector<uint8_t>(K / 64 * N / 8 * 4, 0x77)};
  };
  for (const std::string l : {"layers.0.", "layers.1."}) {
    int4(l + "q_proj", kHidden, 64);
    int4(l + "k_proj", kHidden, 32);
    int4(l + "down", 128, kHidden);
    t[l + "norm.weight"] = {"BF16", {kHidden}, random_bytes(kHidden * 2)};
    t[l + "bias"] = {"BF16", {8}, random_bytes(16)};
    for (uint32_t e = 0; e < kExperts; ++e)
      for (const char* m : {".gate", ".up"}) int4(l + "experts." + std::to_string(e) + m, kHidden, kInter);
  }
  t["embed.weight"] = {"BF16", {512, kHidden}, random_bytes(512 * kHidden * 2)};
  t["visual.patch"] = {"BF16", {4}, random_bytes(8)};
  return t;
}
std::string written(const fs::path& dir, const Tensors& t) {
  safetensors_writer::write_checkpoint(dir, t);
  std::ofstream(dir / "config.json") << "{}";
  return dir.string();
}

struct Card {
  Model model;
  std::vector<Layer> layers{2};
};
ld::Table table(const std::string& dir, Card& c, ld::Share share, const ld::Residence& on) {
  ld::Table t(ld::Checkpoint::open(dir), share);
  t.skip("visual.*", "the image tower");
  t.add(c.model, kModel, Shape{});
  for (uint32_t l = 0; l < 2; ++l) t.add(c.layers[l], kLayer, Shape{l}, l, &on);
  t.close();
  return t;
}
// What the cards hold once `dir` is loaded onto them.
std::string sums(const std::string& dir, uint32_t cards, const std::string& cache, std::vector<Card>& c) {
  std::vector<std::unique_ptr<l0::Context>> own;
  std::vector<l0::Context*> ctx;
  own.push_back(std::make_unique<l0::Context>(0));
  if (cards == 2) own.push_back(std::make_unique<l0::Context>(*own[0], 1));
  const std::vector<uint8_t> on{1, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1};   // layer 0's experts 1 and 4 lie in host memory
  c = std::vector<Card>(cards);
  std::vector<ld::Table> tables;
  for (uint32_t r = 0; r < cards; ++r) ctx.push_back(own[r].get()), tables.push_back(table(dir, c[r], {r, cards}, {on, kExperts}));
  const size_t planned = tables[0].bytes(ld::Place::Card), plain = ze_null::plain(0);
  l0::compress_weights(false);
  std::vector<ld::Table*> all;
  for (ld::Table& t : tables) all.push_back(&t);
  ld::load(all, ctx, {.name = "small", .cache = cache});
  CHECK_EQ(ctx[0]->held_bytes(), planned);
  // what lies in host memory is of the kind a start may lock against swap
  size_t in_host = 0;
  for (const ld::Table& t : tables) in_host += t.bytes(ld::Place::Host);
  CHECK(in_host != 0);
  CHECK_EQ(l0::host_lock().plain, in_host);
  // every weight's memory is asked for as the setting says, and nothing but weights
  { const l0::Mem rows(*ctx[0], l0::MemKind::Device, 4096); }
  l0::compress_weights(true);
  { const l0::Mem weights(*ctx[0], l0::MemKind::Device, 4096, 64, l0::Holds::Weights); }
  CHECK_EQ(ze_null::plain(0) - plain, planned);
  std::string s = ze_null::sums();
  // two cards' columns are one card's: every word of q's and k's codes at its place
  std::vector<uint8_t> q(c[0].layers[1].qk.plane[0].bytes);
  ze_null::read(c[0].layers[1].qk.ptr(), q.data(), q.size());
  const auto file = ld::Checkpoint::open(dir);
  const uint8_t* const from = file->tensor("layers.1.q_proj.qweight", "I32", kHidden / 8 * 64);
  const uint32_t n = c[0].layers[1].qk.N;
  CHECK_EQ(n, 96 / cards);
  for (uint32_t r = 0; r < kHidden / 8; ++r) CHECK(std::memcmp(q.data() + size_t(r) * n * 4, from + size_t(r) * 64 * 4, 64 / cards * 4) == 0);
  c.clear();   // before their contexts
  return s;
}
std::string refusal(const std::string& dir) {
  Card c;
  const std::vector<uint8_t> on(2 * kExperts, 1);
  try {
    table(dir, c, {}, {on, kExperts});
  } catch (const std::runtime_error& e) {
    return e.what();
  }
  return "";
}

// A buffer computed from two tensors, the second one named by `reads`; and the same with that name left out.
struct Computed {
  ld::Slot both;
};
constexpr ld::Line<Computed, Shape> kBoth{
    .to = &Computed::both, .from = "one.weight", .bytes_of = [](const Shape&) { return size_t(48); },
    .made = [](const Shape&, const ld::Named& of, std::span<std::byte> to) {
      std::memcpy(to.data(), of.tensor("one.weight", "BF16", 16), 32);
      std::memcpy(to.data() + 32, of.tensor("two.bias", "BF16", 8), 16);
    },
    .reads = [](const Shape&) { return std::vector<std::string>{"two.bias"}; }};
constexpr std::array kNamed = std::to_array<ld::Line<Computed, Shape>>({kBoth});
constexpr std::array kUnnamed = [] {
  std::array one = kNamed;
  one[0].reads = nullptr;
  return one;
}();
// What the card holds of it, or why it holds nothing. `skip`: a pattern the table skips.
std::string computed(const std::string& dir, const std::array<ld::Line<Computed, Shape>, 1>& lines, const char* skip) {
  l0::Context ctx(0);
  Computed c;
  try {
    ld::Table t(ld::Checkpoint::open(dir), {});
    if (skip) t.skip(skip, "for a reason");
    t.add(c, lines, Shape{});
    t.close();
    ld::Table* const tables[] = {&t};
    l0::Context* const cards[] = {&ctx};
    ld::load(tables, cards, {.name = "computed", .cache = ""});
  } catch (const std::exception& e) {
    return e.what();
  }
  std::string out(48, 0);
  ze_null::read(c.both.ptr(), out.data(), out.size());
  c = {};   // before its context
  return out;
}
}  // namespace

int main() {
  unsetenv("B70_REQUIRE_GPU_LOCK");
  ze_null::whole(true);
  const fs::path root = fs::temp_directory_path() / ("loader_table_test." + std::to_string(getpid()));
  Tensors t = tensors();
  const std::string good = written(root / "good", t);
  std::vector<Card> c;
  for (const uint32_t cards : {1u, 2u}) {
    const std::string plain = sums(good, cards, "", c), cache = (root / "cache").string();
    CHECK(!plain.empty());
    CHECK(sums(good, cards, cache, c) == plain);   // packed, and written
    CHECK(sums(good, cards, cache, c) == plain);   // read
  }
  t["layers.0.extra"] = {"BF16", {4}, random_bytes(8)};
  CHECK(refusal(written(root / "extra", t)).contains("layers.0.extra"));
  t.erase("layers.0.extra");
  t.erase("layers.1.k_proj.scales");
  CHECK(refusal(written(root / "short", t)).contains("layers.1.k_proj.scales"));
  Tensors two;
  two["one.weight"] = {"BF16", {16}, random_bytes(32)};
  two["two.bias"] = {"BF16", {8}, random_bytes(16)};
  const std::string both = written(root / "both", two);
  std::string want(two["one.weight"].bytes.begin(), two["one.weight"].bytes.end());
  want.append(two["two.bias"].bytes.begin(), two["two.bias"].bytes.end());
  CHECK(computed(both, kNamed, nullptr) == want);
  CHECK(computed(both, kUnnamed, "two.*").contains("reads two.bias, which its line does not name"));
  CHECK(computed(both, kNamed, "two.*").contains("two.bias is skipped"));
  fs::remove_all(root);
  std::printf("loader_table_test OK\n");
  return 0;
}
