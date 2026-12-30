#pragma once
// A copy of a model of the registry as the server's scheduler has it (mqb::serve::ServedCopy): the copy on its cards
// (mqb/engine/copy.h), Berghain's rounds over its cards, drafters and prompt pass, its chats' bytes and its pages. It
// names no model and no number of cards.
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "mqb/berghain/round.h"
#include "mqb/engine/copy.h"
#include "mqb/engine/sides/batch_drafters.h"
#include "mqb/engine/sides/batch_prompts.h"
#include "mqb/serve/served_copy.h"

namespace mqb::serve {

class MqbServed final : public ServedCopy {
 public:
  // The model's settings give the times its rounds are planned with; `family` and `settings` outlive the copy. `spare`:
  // mqb::engine::Copy's.
  MqbServed(std::span<l0::Context* const> ctx, const model::ModelFamily& family, const model::Settings& settings,
            const model::CheckpointFacts& checkpoint, const model::CopyAsk& ask,
            std::span<const size_t> spare = {});
  ~MqbServed() override;

  // A drafter as a start loads it.
  struct Drafter {
    const speculation::Kind* kind = nullptr;
    std::string path{};      // its checkpoint; empty: the model's own head
    uint32_t most = 0;       // drafts a request at most; 0: the kind's
  };
  // Between requests, on the thread that calls the copy: these are the drafters, `copies`: a request's own text is one
  // more source of drafts. What is loaded and stays is not loaded again.
  void draft_with(std::span<const Drafter> drafters, bool copies);
  // The model's setting lets drafts branch and a drafter here gives such drafts, but no list verifies them.
  bool trees_missing();
  // Once behind the load and its drafters, before the first request: the prompt pass's calls that launch kernels no whole
  // chunk does (XMXCaesar::warm_calls), and the copy as it was loaded behind them. Says so on stderr; nothing where the
  // settings split no chunk between the cards.
  void warm();
  // Once behind the start's last allocation: a prompt of one row, and the copy as it was loaded behind it. The driver
  // brings every buffer of a card back before the card's next launch, those it moved to swap while the start pinned host
  // memory too; that wait belongs to the start and not to the first request. Says on stderr how long it took.
  void settle_memory();
  mqb::engine::Copy& copy() { return *copy_; }

  void reset_to_load() override;
  berghain::Round& rounds() override { return *rounds_; }
  uint32_t max_len() override { return copy_->max_len(); }
  uint32_t step_rows() override { return step_rows_; }
  uint32_t vocab() override { return family_.info().vocab; }
  uint32_t vocab_used() override { return family_.info().vocab_used; }
  std::string refused(std::span<const uint32_t> prompt, const media_tower::Placed* media) override {
    return copy_->prompt().refused(prompt, media);
  }
  uint32_t next_point(uint32_t pos, uint32_t end) override {
    return prefill::next_point(copy_->prompt().facts(), pos, end);
  }
  std::shared_ptr<void> expect(std::span<const uint32_t> prompt, uint32_t from) override {
    return copy_->prompt().expect(prompt, from);
  }
  Pages pages() override;
  uint32_t pages_held(uint32_t r) override { return conductor().pool().held_now(r); }
  bool take_pages(uint32_t r, uint32_t upto) override { return conductor().take_pages(r, upto); }
  bool borrow_pages() override { return conductor().borrow_pages(); }
  bool give_back_pages() override { return conductor().give_back_pages(); }
  uint32_t pages_in_last(uint32_t r) override { return conductor().pages_in_last(r); }
  std::string_view lender() override { return lends_.from; }
  bool state_lost(uint32_t r) override { return conductor().lost(r); }
  void set_media(uint32_t r, std::shared_ptr<const media_tower::Placed> rows) override;
  std::span<const float> head(uint32_t r) override { return heads_.at(r); }
  void on_stored(std::function<void(uint32_t, uint32_t)> stored) override { stored_ = std::move(stored); }

  uint32_t slots() override { return ask_.requests; }
  uint32_t pos(uint32_t r) override { return conductor().pos(r); }
  void reset(uint32_t r) override { conductor().reset(r); }
  uint32_t block() override { return mnemosyne::kKvPage; }
  uint32_t restore_grid() override { return copy_->prompt().facts().grid; }
  size_t state_bytes() override { return conductor().state_bytes(); }
  size_t kv_bytes(uint32_t n) override { return conductor().kv_bytes(n); }
  uint64_t kv_form() override { return copy_->share(0).kv_key(); }
  uint64_t drafter_key() override { return copy_->drafters().key(); }
  size_t head_bytes() override { return size_t(vocab()) * sizeof(float); }
  void load_head(uint32_t r, const void* host) override;
  void save_state(uint32_t r, void* host) override { conductor().save_state(r, host); }
  void save_snapshot(uint32_t r, uint32_t at, void* host) override { conductor().save_snapshot(r, at, host); }
  void save_kv(uint32_t r, uint32_t begin, uint32_t end, void* host) override { conductor().save_kv(r, begin, end, host); }
  bool saved() override { return conductor().copier().saved(); }
  void save_wait() override { conductor().copier().save_wait(); }
  uint64_t saves(uint32_t) override { return conductor().copier().saves(); }
  bool saves_ended(uint32_t, uint64_t after, uint64_t upto) override { return conductor().copier().saved(after, upto); }
  void load_state(uint32_t r, const void* host, uint32_t pos) override { conductor().load_state(r, host, pos); }
  void load_kv(uint32_t r, uint32_t begin, uint32_t end, const void* host) override {
    conductor().load_kv(r, begin, end, host);
  }
  void restore_beside(uint32_t, bool on) override { conductor().copier().restore_beside(on); }
  bool restore_done(uint32_t r) override { return conductor().copier().restored(r); }
  void restore_wait(uint32_t r) override { conductor().copier().restore_wait(r); }
  void keep_pages(uint32_t r, uint32_t upto) override { conductor().keep_pages(r, upto); }
  bool share_page(uint32_t r, uint32_t index, uint32_t from) override { return conductor().share_page(r, index, from); }

 private:
  struct Clock final : berghain::Clock {
    double ms() override {
      return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
  };
  mqb::engine::Conductor& conductor() { return copy_->conductor(); }

  const model::ModelFamily& family_;
  const model::Settings& settings_;
  model::CopyAsk ask_;
  const model::Prices* prices_;
  const model::DraftBehind* behind_;
  std::unique_ptr<mqb::engine::Copy> copy_;
  std::function<void(uint32_t, uint32_t)> stored_;
  Clock clock_;
  std::unique_ptr<mqb::engine::BatchPrompts> prompts_;
  std::unique_ptr<mqb::engine::BatchDrafters> drafters_;
  std::unique_ptr<berghain::Round> rounds_;
  struct Loaded {
    Drafter of;
    uint32_t source = 0;
  };
  std::vector<Loaded> loaded_;
  uint32_t step_rows_ = 1;
  std::vector<std::vector<float>> heads_;     // by place
  model::FamilyCard::Lends lends_;            // what every card can lend
};

}  // namespace mqb::serve
