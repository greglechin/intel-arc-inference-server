#include "model/small_family/small_media.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <new>
#include <stdexcept>
#include <thread>
#include <utility>

#include "l0/cmdlist.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "model/small_family/small_kernels.h"
#include "server/sha256.h"

namespace small {
namespace {

constexpr uint32_t kIn = 8;   // values of an input row
std::atomic<bool> held{false};
std::atomic<uint8_t*> poked{nullptr};   // a word of the last tower made

uint32_t rows_of(size_t bytes) { return uint32_t((bytes + kIn - 1) / kIn); }
uint32_t id_of_row(const uint16_t* values) {
  uint32_t sum = 0;
  for (uint32_t i = 0; i < kIn; ++i) sum = sum * 31 + values[i];
  return sum % (kVocab - 2);
}
std::string_view text_of(const mqb::media_tower::File& f) { return {reinterpret_cast<const char*>(f.bytes.data()), f.bytes.size()}; }

// small_tower(input rows, rows out, the embedding's words, rows)
bool tower_rows(const ze_null::Launch& l) {
  if (held) return false;
  for (uint32_t r = 0; r < l.value<uint32_t>(3); ++r) {
    const auto in = get<std::array<uint16_t, kIn>>(l.ptr(0) + r * sizeof(uint16_t) * kIn);
    put(l.ptr(1) + 4 * r, get<uint32_t>(l.ptr(2) + 4 * id_of_row(in.data())));
  }
  return true;
}

class SmallTower final : public mqb::media_tower::Tower {
 public:
  ~SmallTower() override { poked = nullptr; }
  SmallTower(l0::Context& card, const Memory& memory, uint32_t files, uint32_t most_rows)
      : module_(card.module(module_file())), files_(files), rows_(most_rows),
        weights_(card, l0::MemKind::Device, memory.weights), scratch_(card, l0::MemKind::Device, memory.scratch) {
    std::array<uint32_t, kVocab> table;
    for (uint32_t id = 0; id < kVocab; ++id) table[id] = embed(id);
    ze_null::write(weights_.ptr(), table.data(), sizeof table);
    poked = weights_.as<uint8_t>();
  }
  void record(std::span<const mqb::media_tower::Input* const> inputs, std::span<uint16_t* const> out, l0::CmdList& list,
              std::vector<Stage>* stages) override {
    if (inputs.size() > files_ || inputs.size() != out.size()) throw std::logic_error("small tower: more files than a run takes");
    for (size_t i = 0; i < inputs.size(); ++i) {
      const uint32_t rows = inputs[i]->grid.rows();
      if (rows > rows_) throw std::logic_error("small tower: a file of too many rows");
      uint8_t* const in = scratch_.as<uint8_t>() + i * rows_ * (2 * kIn + 4);
      uint8_t* const made = in + size_t(rows_) * 2 * kIn;
      list.copy(in, inputs[i]->values.data(), size_t(rows) * 2 * kIn);
      l0::Kernel k = module_->kernel("small_tower");
      k.group_size(16);
      k.arg_ptr(0, in);
      k.arg_ptr(1, made);
      k.arg_ptr(2, weights_.ptr());
      k.arg(3, rows);
      list.launch(k, rows);
      list.copy(out[i], made, size_t(rows) * 4);
      if (stages) {
        stages->push_back({"input", std::vector<uint16_t>(size_t(rows) * kIn)});
        list.copy(stages->back().rows.data(), in, size_t(rows) * 2 * kIn);
      }
    }
  }
  Memory memory() const override { return {.weights = weights_.size(), .scratch = scratch_.size()}; }

 private:
  std::shared_ptr<l0::Module> module_;
  uint32_t files_, rows_;
  l0::Mem weights_, scratch_;
};

}  // namespace

void hold_tower(bool on) {
  held = on;
  if (uint8_t* const p = on ? nullptr : poked.load()) put(p, get<uint32_t>(p));   // a write: what stands is asked again
}

mqb::media_tower::File file_of(std::string_view text, mqb::media_tower::Kind kind) {
  return {.kind = kind, .bytes = {reinterpret_cast<const uint8_t*>(text.data()), text.size()}};
}
std::vector<uint32_t> tower_ids(std::string_view text) {
  std::vector<uint32_t> ids;
  for (size_t at = 0; at < text.size(); at += kIn) {
    std::array<uint16_t, kIn> v{};
    for (size_t i = 0; i < kIn && at + i < text.size(); ++i) v[i] = uint8_t(text[at + i]);
    ids.push_back(id_of_row(v.data()));
  }
  return ids;
}

SmallUnits::SmallUnits(FileOptions options, const mqb::media_tower::Bounds& bounds) : options_(std::move(options)) {
  const uint64_t most = bounds.most != 0 ? std::min(bounds.most, options_.most) : options_.most;
  info_ = {.name = options_.kind == mqb::media_tower::Kind::Image ? "small image tower" : "small audio encoder",
           .kind = options_.kind,
           .width = options_.width,
           .layout = {.pad = kFilePad, .line = options_.line},
           .bounds = {.least = bounds.least, .most = most},
           .most_rows = rows_of(most),
           .run_files = options_.run_files,
           .usual_rows = options_.usual_rows,
           .request_most = 4 * most,
           .identity = options_.identity};
  ze_null::kernel("small_tower", tower_rows);
}

mqb::media_tower::Grid SmallUnits::grid_of(size_t bytes) const {
  const uint32_t rows = rows_of(bytes), w = options_.columns ? options_.columns : rows;
  if (rows % w != 0) throw std::logic_error("small tower: a file of no whole lines");
  return {.h = rows / w, .w = w};
}
mqb::media_tower::Probed SmallUnits::probe(const mqb::media_tower::File& file) const {
  const std::string_view text = text_of(file);
  if (text.empty()) throw std::invalid_argument("an empty file");
  if (text.size() > info_.bounds.most)
    throw std::invalid_argument("the file has " + std::to_string(text.size()) + " bytes, over the largest of " +
                                std::to_string(info_.bounds.most));
  return {.grid = grid_of(text.size()), .host_bytes = options_.host_bytes, .size = text.size()};
}
mqb::media_tower::Input SmallUnits::prepare(const mqb::media_tower::File& file) const {
  const std::string_view text = text_of(file);
  if (options_.preparing) options_.preparing(text);
  if (text.starts_with("fake:refuse")) throw std::invalid_argument("the file is refused");
  if (text.starts_with("fake:no memory")) throw std::bad_alloc();
  if (text.starts_with("fake:fault")) throw std::runtime_error("the card is gone");
  if (text.starts_with("fake:slow")) std::this_thread::sleep_for(std::chrono::milliseconds(500));
  const mqb::media_tower::Grid grid = grid_of(text.size());
  mqb::media_tower::Input in{.grid = grid, .out = grid, .dim = kIn, .values = std::vector<uint16_t>(size_t(grid.rows()) * kIn)};
  std::ranges::transform(file.bytes, in.values.begin(), [](uint8_t b) { return uint16_t(b); });
  in.digest = server::sha256(in.values.data(), in.values.size() * sizeof(uint16_t));
  return in;
}
mqb::media_tower::Tower::Memory SmallUnits::memory() const {
  return {.weights = options_.weights, .scratch = size_t(info_.run_files) * info_.most_rows * (2 * kIn + 4)};
}
std::unique_ptr<mqb::media_tower::Tower> SmallUnits::tower(l0::Context& card) const {
  return std::make_unique<SmallTower>(card, memory(), info_.run_files, info_.most_rows);
}

}  // namespace small
