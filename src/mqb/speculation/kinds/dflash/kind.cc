#include "mqb/speculation/kinds/dflash/kind.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "model/settings.h"
#include "mqb/loader/snapshot.h"
#include "mqb/speculation/kinds/dflash/drafter.h"
#include "mqb/speculation/kinds/dflash/recorder.h"

namespace mqb::speculation::dflash {
namespace {

DFlashDesc read(const Load& load) {
  return dflash_desc_from_config(
      mqb::loader::read_json(mqb::loader::resolve_snapshot(std::string(load.path)) + "config.json"));
}

class BlockKind final : public Kind {
 public:
  BlockKind(uint32_t number, std::string_view name) : number_(number), name_(name) {}

  std::string_view name() const override { return name_; }
  uint32_t number() const override { return number_; }

  Wants wants(const Load& load) const override {
    const DFlashDesc d = read(load);
    if (!mine(d)) throw std::runtime_error(not_mine(d));
    return {.layers = d.taps, .window = d.max_window(), .most = load.most ? load.most : d.max_k()};
  }

  void check(const Load& load, const model::Settings& settings) const override {
    for (const model::BlockDrafter& as : settings.drafters)
      if (uint32_t(as.kind) == number_) return check_drafter(read(load), as, settings.name);
    throw std::runtime_error(std::string(settings.name) + "'s settings describe no " + std::string(name_) + " drafter");
  }

  bool fits(std::span<Taps* const> cards, const Load& load, std::string* why) const override {
    std::string none;
    std::string& say = why ? *why : none;
    const DFlashDesc d = read(load);
    if (!mine(d)) return say = not_mine(d), false;
    if (load.most > d.max_k())
      return say = std::to_string(load.most) + " drafts are more than its block of " + std::to_string(d.block) +
                   " rows gives (" + std::to_string(d.max_k()) + ")",
             false;
    const TapRows t = cards[0]->rows();
    if (!std::ranges::equal(t.layers, d.taps))
      return say = "the model does not tap the layers the drafter reads", false;
    return form(d, cards, load, say) != nullptr;
  }

  std::vector<size_t> plan(std::span<Taps* const> cards, const Load& load) const override {
    const DFlashDesc d = read(load);
    std::vector<size_t> bytes;
    const std::vector<Plan> parts = found(d, cards, load).plan(d, cards, load);
    for (size_t c = 0; c < parts.size(); ++c)
      bytes.push_back(parts[c].bytes + flow_bytes(d, parts[c].heads, parts[c].places, *cards[c], load));
    return bytes;
  }

  model::CrossingAsk crossings(std::span<Taps* const> cards, const Load& load) const override {
    const DFlashDesc d = read(load);
    return found(d, cards, load).crossings(d, cards, load);
  }

  std::unique_ptr<Drafter> make(std::span<l0::Context* const> ctx, std::span<Taps* const> taps,
                                std::span<const model::CardSeat> own, const Load& load) const override {
    const DFlashDesc d = read(load);
    return make_drafter(ctx, taps, found(d, taps, load).make(ctx, taps, own, load), load);
  }

 private:
  bool mine(const DFlashDesc& d) const {
    return number_ == kDSpine ? d.dspine() : d.form == DFlashForm::Vllm && d.v2();
  }
  std::string not_mine(const DFlashDesc& d) const {
    return "the checkpoint is a " + d.architecture + ", not a " + std::string(name_) + " drafter";
  }
  static const Form* form(const DFlashDesc& d, std::span<Taps* const> cards, const Load& load,
                          std::string& why) {
    why.clear();
    for (const Form* f : forms()) {
      std::string say;
      if (f->fits(d, cards, load, &say)) return f;
      if (!say.empty()) why = say;
    }
    if (why.empty()) why = "the build holds no kernels for its shapes";
    return nullptr;
  }
  static const Form& found(const DFlashDesc& d, std::span<Taps* const> cards, const Load& load) {
    std::string why;
    if (const Form* f = form(d, cards, load, why)) return *f;
    throw std::runtime_error("speculation::dflash: " + why);
  }

  const uint32_t number_;
  const std::string_view name_;
};

}  // namespace

const Kind& dflash2() {
  static const BlockKind k(kDFlash2, "DFlash 2");
  return k;
}
const Kind& dspine() {
  static const BlockKind k(kDSpine, "DSpine");
  return k;
}

}  // namespace mqb::speculation::dflash
