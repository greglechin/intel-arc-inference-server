#include "mqb/serve/mqb_served.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <format>
#include <numeric>
#include <print>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/host_memory.h"
#include "mqb/engine/sides/prices.h"
#include "mqb/mnemosyne/kv_form.h"
#include "mqb/serve/family_drafter.h"

namespace mqb::serve {

MqbServed::MqbServed(std::span<l0::Context* const> ctx, const model::ModelFamily& family,
                     const model::Settings& settings, const model::CheckpointFacts& checkpoint,
                     const model::CopyAsk& ask, std::span<const size_t> spare)
    : family_(family), settings_(settings), ask_(ask), prices_(&settings.prices.at(uint32_t(ctx.size()))),
      behind_(settings.choices.draft_behind_verify.find(uint32_t(ctx.size()))), heads_(ask.requests) {
  const mqb::engine::BatchCards::Prices prices{
      .ms = [p = prices_, kv = ask.kv](const model::ListRow& l) {
        return mqb::engine::step_ms(*p, l.rows, l.role == model::ListRole::Tree, kv);
      },
      .rest_ms = prices_->rest};
  copy_ = std::make_unique<mqb::engine::Copy>(ctx, family, checkpoint, ask,
                                               mqb::engine::Copy::prompt_of(settings, uint32_t(ctx.size()), ask), prices,
                                               spare);
  conductor().copier().save_beside(true);
  prompts_ = std::make_unique<mqb::engine::BatchPrompts>(
      *copy_, mqb::engine::call_ms(*prices_, ask.pass), [this](berghain::Request r, uint32_t at) {
        if (stored_) stored_(r, at);
      });
  lends_ = copy_->share(0).lends();
  for (uint32_t c = 1; c < copy_->cards(); ++c) lends_.pages = std::min(lends_.pages, copy_->share(c).lends().pages);
  draft_with({}, false);
}

MqbServed::~MqbServed() {
  if (!copy_) return;
  try {
    conductor().copier().save_wait();
  } catch (const std::exception&) {   // a failed save's memory is the store's to give up
  }
}

void MqbServed::draft_with(std::span<const Drafter> drafters, bool copies) {
  speculation::SpeculationEngine& engine = copy_->drafters();
  const auto same = [](const Drafter& a, const Drafter& b) {
    return a.kind == b.kind && a.path == b.path && a.most == b.most;
  };
  if (rounds_) rounds_->step({}, {});   // a draft that waits on the cards is given up while its drafter is there
  rounds_.reset();
  drafters_.reset();
  std::erase_if(loaded_, [&](const Loaded& l) {
    if (std::ranges::any_of(drafters, [&](const Drafter& d) { return same(d, l.of); })) return false;
    engine.unload(l.source);
    return true;
  });
  const prefill::Pass pass = ask_.pass == model::PromptPass::L0Int8 ? prefill::Pass::L0Int8 : prefill::Pass::L0;
  const prefill::Room room = copy_->prompt_copy().units(0).room(pass);
  const prefill::Cut cut = prefill::cut_of(settings_, copy_->cards(), pass, ask_.deterministic);
  for (const Drafter& d : drafters) {
    if (std::ranges::any_of(loaded_, [&](const Loaded& l) { return same(d, l.of); })) continue;
    loaded_.push_back({d, engine.load(*d.kind, drafter_load(d.path, d.most, ask_.draft_trees, cut, room))});
  }
  copy_->batch().lists();
  drafters_ = std::make_unique<mqb::engine::BatchDrafters>(engine, prices_, behind_);
  rounds_ = std::make_unique<berghain::Round>(
      copy_->batch(), *drafters_, *prompts_, clock_,
      berghain::Round::Rules{.copies = copies, .plain_share = settings_.choices.plain_share.at(copy_->cards()).share});
  step_rows_ = 1;
  if (copies || !drafters.empty())
    for (const berghain::ListFacts& l : copy_->batch().facts().lists)
      step_rows_ = std::max(step_rows_, l.run != 0 ? l.run : l.rows);
}

bool MqbServed::trees_missing() {
  return std::ranges::any_of(loaded_, [&](const Loaded& l) { return copy_->drafters().facts(l.source).pairs; }) &&
         std::ranges::none_of(copy_->batch().facts().lists, &berghain::ListFacts::trees);
}

void MqbServed::warm() {
  const auto t0 = std::chrono::steady_clock::now();
  std::string ran;
  for (const prefill::XMXCaesar::WarmCall& call : copy_->prompt().warm_calls()) {
    const uint32_t pages = call.requests * mnemosyne::kv_pages(call.rows);
    if (call.requests > slots() || pages > conductor().pool().pages_free()) continue;   // no prompts of this server do that
    std::vector<uint32_t> requests(call.requests);
    std::iota(requests.begin(), requests.end(), 0u);
    copy_->prompt().warm(requests, call.rows);
    reset_to_load();
    ran += std::format("{}{:d}{}", ran.empty() ? "" : ", ", call.rows, call.requests > 1 ? " of two requests" : "");
  }
  if (!ran.empty())
    std::print(stderr, "prompt pass: calls whose rows the {:d} cards split run once at load ({} rows), {:.0f} ms\n", copy_->cards(),
               ran, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
}

void MqbServed::settle_memory() {
  const auto t0 = std::chrono::steady_clock::now();
  const uint64_t moved = common::host_swap().moved;
  copy_->prompt().warm(std::array{0u}, 1);
  reset_to_load();
  const uint64_t swapped = common::host_swap().moved - moved;
  std::print(stderr, "first row on the {:d} card{}: {:.0f} ms{}\n", copy_->cards(), copy_->cards() == 1 ? "" : "s",
             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
             swapped > common::kSwapSeen ? std::format(" - the machine swapped {:.1f} GB meanwhile: it is short of memory, and other programs "
                                               "or --prefix-cache-gb should take less", swapped / 1e9)
                                 : "");
}

void MqbServed::reset_to_load() {
  rounds_->step({}, {});
  save_wait();
  for (uint32_t r = 0; r < slots(); ++r) conductor().reset(r);
  while (give_back_pages()) {
  }
}

ServedCopy::Pages MqbServed::pages() {
  const mnemosyne::MQBMnemosyne& pool = conductor().pool();
  const uint32_t borrowed = pool.borrowed_now();
  return {.now = pool.total_now(), .free = pool.free_now(), .borrowed = borrowed,
          .ceiling = pool.total_now() - borrowed + lends_.pages};
}

void MqbServed::set_media(uint32_t r, std::shared_ptr<const media_tower::Placed> rows) {
  for (uint32_t c = 0; c < copy_->cards(); ++c) conductor().card(c).media(r, rows);
}

void MqbServed::load_head(uint32_t r, const void* host) {
  std::vector<float>& row = heads_.at(r);
  row.resize(vocab());
  std::memcpy(row.data(), host, head_bytes());
}

}  // namespace mqb::serve
