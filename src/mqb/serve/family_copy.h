#pragma once
// A model of the registry on its cards, as a program starts one: what its checkpoint says, the cards opened, and the
// context and the pages that fit beside its share (ModelFamily::plan). It names no model.
#include <algorithm>
#include <cstdint>
#include <format>
#include <functional>
#include <optional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cli/checkpoint.h"
#include "cli/hardware_check.h"
#include "cli/max_len.h"
#include "cli/pipeline_args.h"
#include "cli/prefill_chunk.h"
#include "l0/context.h"
#include "mqb/loader/snapshot.h"
#include "model/limits.h"
#include "model/model_family.h"
#include "mqb/engine/card/card.h"
#include "mqb/mnemosyne/kv_form.h"

namespace mqb::serve {

// The cards of one copy, `cards` of them, in rank order; the first owns what the others share.
inline std::vector<std::unique_ptr<l0::Context>> open_cards(uint32_t cards) {
  std::vector<std::unique_ptr<l0::Context>> own;
  own.push_back(std::make_unique<l0::Context>(cards > 1 ? cli::active_pair[0] : 0));
  for (uint32_t r = 1; r < cards; ++r) own.push_back(std::make_unique<l0::Context>(*own[0], cli::active_pair.at(r)));
  for (const auto& a : own)
    for (const auto& b : own)
      if (a != b && !a->can_access_peer(*b))
        throw std::runtime_error(
            "the cards cannot access each other's memory (zeDeviceCanAccessPeer), and cards that share a model write "
            "into each other's: it needs the P2P-capable kernel and the cards under one root complex "
            "(docs/01-hardware.md)");
  return own;
}

// The K/V form a copy runs: `flag` (--kv-cache; empty: the model's choice). A model's settings name the one its int8 prompt
// pass is bound to, where it is.
inline model::KvForm kv_form(const model::FamilyInfo& info, model::PromptPass pass, const std::string& flag) {
  const auto& int8 = info.settings->prompt.int8;
  const model::Int8Cache* const bound = pass == model::PromptPass::L0Int8 && int8 && int8->cache ? &*int8->cache : nullptr;
  const model::KvForm own = bound ? bound->form : model::KvForm::Bf16;
  if (flag.empty()) return own;
  const model::KvForm asked = cli::parse_kv_cache_arg(flag) == mnemosyne::KvCache::Int8 ? model::KvForm::Int8 : model::KvForm::Bf16;
  if (bound && asked != own)
    throw std::runtime_error(std::format("{}: --prefill-backend l0-int8 does not run on the {} K/V cache: {}; drop "
                                         "--kv-cache {}, or use the bf16 prompt pass (--prefill-backend l0)",
                                         info.name, flag, bound->reason, flag));
  if (asked != own && !std::ranges::contains(info.kv_forms, asked))
    throw std::runtime_error(std::format("{} has no {} K/V cache; drop --kv-cache {}", info.name, flag, flag));
  return asked;
}

// The model's own options of those asked for (one without a value is not). A model whose experts the CPU has no
// arithmetic for is not asked to compute them there: a start says so before it opens a card.
inline std::vector<model::CopyAsk::Option> model_options(const model::FamilyInfo& info,
                                                         std::span<const model::CopyAsk::Option> asked) {
  std::vector<model::CopyAsk::Option> own;
  for (const model::CopyAsk::Option& o : asked) {
    if (o.value.empty() || !std::ranges::contains(info.options, o.name)) continue;
    if (o.name == "host-experts" && o.value == "cpu" && !info.limits->experts.cpu)
      throw std::runtime_error(std::format("--host-experts cpu: the CPU computes no experts of {}; it takes gpu, which "
                                           "reads them over PCIe into the card", info.name));
    own.push_back(o);
  }
  return own;
}

// A prompt chunk's most rows as `flag` (--prefill-chunk) asks; 0: none asked, the start settles them.
inline uint32_t chunk_rows(const model::FamilyInfo& info, model::PromptPass pass, const cli::flags::Arg<std::string>& flag) {
  const uint32_t rows = cli::prefill_chunk_asked(flag), widest = info.limits->rows(pass == model::PromptPass::L0Int8);
  if (rows > widest) throw std::runtime_error(cli::chunk_too_wide(rows, widest));
  return rows;
}

inline size_t total(const model::FamilyCard::Memory& m) { return m.weights + m.kv + m.state + m.scratch; }
// The memory a start takes of a card for a share whose plan is `m`: the share, and the card engine's own beside it.
inline size_t taken(const model::FamilyCard::Memory& m) { return total(m) + mqb::engine::card::Card::own_bytes(m); }

// The bytes a drafter takes of each card of a copy made for an ask, by rank (FamilyDrafter::bytes); empty: nothing.
using DrafterBytes = std::function<std::vector<size_t>(const model::CopyAsk&, uint32_t cards)>;
inline size_t of_card(const std::vector<size_t>& bytes, uint32_t rank) { return bytes.empty() ? 0 : bytes.at(rank); }

// The bytes a card has left beside its share of `ask`, its drafter and `reserve`, by rank: what a share may hold weights in a second
// form in (model::CardSeat::spare_bytes).
inline std::vector<size_t> spare(const model::ModelFamily& family, const model::CheckpointFacts& checkpoint,
                                 const model::CopyAsk& ask, std::span<const size_t> memory, size_t reserve,
                                 const DrafterBytes& drafter) {
  const std::vector<size_t> beside = drafter(ask, uint32_t(memory.size()));
  std::vector<size_t> left;
  for (uint32_t r = 0; r < memory.size(); ++r) {
    const size_t used = taken(family.plan(checkpoint, ask, r, uint32_t(memory.size()))) + of_card(beside, r) + reserve;
    left.push_back(used < memory[r] ? memory[r] - used : 0);
  }
  return left;
}

// The ask with the context and the pool settled: `len` as asked, or the most positions that fit every card beside
// its drafter and `reserve` bytes, at most what the model was trained on. The requests share the pool, and one may use all of it.
// A model whose least plan leaves weights in host memory runs faster with them on the cards: a length nobody asked for
// takes no room from them past kFloorLen positions.
// Where the model lends the pool its last pages (ModelFamily::pool_growth), max_len counts them and pool_pages holds
// those that are there from the start: spare() then gives the model the others' room. Weights that may lie in host memory
// (Memory::host) leave the cards for such pages once requests ask for them, so max_len goes on to what the pool reaches
// without them; the start's pages are the same whatever length was asked for.
inline constexpr uint32_t kFloorLen = 65536;
// The most pages the pool of `ask` comes to with every loan the cards hold beside its share, its drafter and `reserve`.
inline uint32_t reach_pages(const model::ModelFamily& family, const model::CheckpointFacts& checkpoint,
                            const model::CopyAsk& ask, std::span<const size_t> memory, size_t reserve,
                            const DrafterBytes& drafter) {
  const uint32_t cards = uint32_t(memory.size()), step = family.pool_growth(ask, cards).step;
  if (step == 0) return ask.pool_pages;
  // a page's bytes, of two pools that both start below the length or both hold it
  model::CopyAsk one = ask;
  if (ask.pool_pages + 1 >= mnemosyne::kv_pages(ask.max_len))
    one.max_len = uint32_t(std::min<uint64_t>(ask.max_len, uint64_t(ask.pool_pages) * mnemosyne::kKvPage));
  model::CopyAsk more = one;
  ++more.pool_pages;
  const std::vector<size_t> beside = drafter(ask, cards);
  size_t loans = SIZE_MAX;
  for (uint32_t r = 0; r < cards; ++r) {
    const model::FamilyCard::Memory m = family.plan(checkpoint, ask, r, cards);
    const size_t used = taken(m) + of_card(beside, r) + reserve;
    const size_t loan = step * (family.plan(checkpoint, more, r, cards).kv - family.plan(checkpoint, one, r, cards).kv);
    loans = std::min(loans, used < memory[r] ? (memory[r] - used) / loan : 0);
  }
  return ask.pool_pages + uint32_t(std::min<size_t>(loans, UINT32_MAX / 2 / step)) * step;
}
inline model::CopyAsk fit_pool(const model::ModelFamily& family, const model::CheckpointFacts& checkpoint,
                               model::CopyAsk ask, std::span<const size_t> memory, size_t reserve, const cli::MaxLenArg& len,
                               const DrafterBytes& drafter) {
  const uint32_t trained = family.info().trained_context, most = len.is_auto ? trained : len.value;
  if (most > trained)
    throw std::runtime_error(std::format("--max-len {} exceeds the {} positions {} was trained on", most, trained,
                                         family.info().name));
  if (!family.info().writes) {   // no pages: a request leaves nothing on the cards
    ask.pool_pages = 0;
    ask.max_len = most;
    for (uint32_t r = 0; r < memory.size(); ++r)
      if (const size_t need = taken(family.plan(checkpoint, ask, r, uint32_t(memory.size()))) + reserve; need > memory[r])
        throw std::runtime_error(std::format("{} does not fit: a card has {:.2f} GB for it and it needs {:.2f} GB with "
                                             "{:.2f} GB kept free", family.info().name, memory[r] / 1e9, need / 1e9,
                                             reserve / 1e9));
    return ask;
  }
  const auto with = [&](uint32_t pages) {
    model::CopyAsk a = ask;
    a.pool_pages = pages;
    a.max_len = uint32_t(std::min<uint64_t>(most, uint64_t(pages) * mnemosyne::kKvPage));
    return a;
  };
  // `whole`: with every weight on the cards
  const auto fits = [&](uint32_t pages, bool whole) {
    const model::CopyAsk a = with(pages);
    const std::vector<size_t> beside = drafter(a, uint32_t(memory.size()));
    for (uint32_t r = 0; r < memory.size(); ++r) {
      const model::FamilyCard::Memory m = family.plan(checkpoint, a, r, uint32_t(memory.size()));
      if (taken(m) + of_card(beside, r) + (whole ? m.host : 0) + reserve > memory[r]) return false;
    }
    return true;
  };
  const uint32_t each = mnemosyne::kv_pages(most), all = each * ask.requests, cards = uint32_t(memory.size());
  // A pool that grows starts as it would for no length asked for, and comes to the length by its loans.
  const auto growth = [&](uint32_t pages) {
    model::CopyAsk a = with(pages);
    a.max_len = most;
    return family.pool_growth(a, cards);
  };
  const bool open = len.is_auto || growth(kFloorLen / mnemosyne::kKvPage * 2).step != 0;
  const auto largest = [&](uint32_t lo, bool whole) {   // the most pages from `lo` on that fit; 0: not even `lo`
    if (!fits(lo, whole)) return 0u;
    for (uint32_t hi = all; lo < hi;) {
      const uint32_t mid = lo + (hi - lo + 1) / 2;
      if (fits(mid, whole)) lo = mid;
      else hi = mid - 1;
    }
    return lo;
  };
  uint32_t pages = largest(open ? 1 : each, open);
  if (const uint32_t floor = mnemosyne::kv_pages(std::min(most, kFloorLen));
      open && pages < floor && fits(floor, false))
    pages = floor;
  if (pages == 0) {
    const model::CopyAsk least = with(open ? 1 : each);
    const model::FamilyCard::Memory m = family.plan(checkpoint, least, 0, uint32_t(memory.size()));
    throw std::runtime_error(std::format(
        "{} does not fit at {} positions: a card holds {:.2f} GB and needs {:.2f} GB of weights, {:.2f} GB of K/V, "
        "{:.2f} GB of state and scratch, {:.2f} GB of its drafter, with {:.2f} GB kept free - a smaller --max-len, --kv-cache int8 or "
        "--parallel tp takes less",
        family.info().name, least.max_len, memory[0] / 1e9, m.weights / 1e9, m.kv / 1e9, (m.state + m.scratch) / 1e9,
        of_card(drafter(least, uint32_t(memory.size())), 0) / 1e9, reserve / 1e9));
  }
  model::CopyAsk a = with(pages);
  if (const model::ModelFamily::PoolGrowth grow = growth(pages); grow.step != 0 && pages > grow.start) {
    // the pages past the start come in whole loans
    const uint32_t down = grow.start + (pages - grow.start) / grow.step * grow.step, up = down + grow.step;
    if (down != pages && fits(up, open)) pages = up;
    else if (down >= (open ? 1 : each)) pages = down;
    else return a;   // no whole loan fits beside the length asked for
    a = with(pages);
    a.pool_pages = growth(pages).start;
  }
  if (a.max_len < most) {
    const uint32_t held = std::exchange(a.max_len, most);
    const uint64_t reach = uint64_t(reach_pages(family, checkpoint, a, memory, reserve, drafter)) * mnemosyne::kKvPage;
    a.max_len = std::max(held, uint32_t(std::min<uint64_t>(most, reach)));
  }
  return a;
}

// The wider prompt chunks that the settings let a start of the pass take on so many cards; none: Cut::width alone.
inline const common::jsonc::List<model::CutWidth, 4>& wider_of(const model::ModelFamily& family, model::PromptPass pass,
                                                               uint32_t cards) {
  static constexpr common::jsonc::List<model::CutWidth, 4> kNone{};
  const model::Settings* const settings = family.info().settings;
  const model::Cut* const cut = settings ? settings->prompt.cut.find(cards) : nullptr;
  if (!cut) return kNone;
  return pass == model::PromptPass::L0Int8 && cut->wide_l0_int8 ? cut->wide_l0_int8->wider : cut->wider;
}

// The prompt scratch behind the pool, `ask` with the first width: a wider one of the settings for the pass on so many cards
// where there is room (model::planned_width), else as it is.
inline model::CopyAsk widen(const model::ModelFamily& family, const model::CheckpointFacts& checkpoint,
                            const model::CopyAsk& ask, std::span<const size_t> memory, size_t reserve,
                            const DrafterBytes& drafter) {
  const uint32_t cards = uint32_t(memory.size());
  const auto& wider = wider_of(family, ask.pass, cards);
  if (wider.size() == 0) return ask;
  const std::vector<size_t> left = spare(family, checkpoint, ask, memory, reserve, drafter);
  model::CopyAsk a = ask;
  a.chunk_rows = model::planned_width(
      ask.chunk_rows, wider, uint32_t(std::min<uint64_t>(ask.max_len, uint64_t(ask.pool_pages) * mnemosyne::kKvPage)),
      [&](uint32_t rows) {
        a.chunk_rows = rows;
        return family.at_width(checkpoint, a, left);
      },
      [&](uint32_t rows, uint32_t mb) {
        a.chunk_rows = rows;
        const std::vector<size_t> beside = drafter(a, cards);
        for (uint32_t r = 0; r < cards; ++r)
          if (taken(family.plan(checkpoint, a, r, cards)) + of_card(beside, r) + reserve + size_t(mb) * 1'000'000 > memory[r])
            return false;
        return true;
      });
  return a;
}

// The ask of a start: the first width of a prompt chunk (model::settled), the context and the pool settled beside it
// (fit_pool), then the prompt scratch (widen), whose width stays where one was asked for. The pool takes every
// page the cards have left; a width that may take pages from it (CutWidth::from_pool) has as many as its scratch needs,
// where one request still reaches as far.
inline model::CopyAsk fit(const model::ModelFamily& family, const model::CheckpointFacts& checkpoint, model::CopyAsk ask,
                          std::span<const size_t> memory, size_t reserve, const cli::MaxLenArg& len,
                          const DrafterBytes& drafter) {
  const uint32_t cards = uint32_t(memory.size());
  const bool asked = ask.chunk_rows != 0;
  ask.max_len = len.is_auto ? family.info().trained_context : len.value;
  const model::CopyAsk pool = fit_pool(family, checkpoint, model::settled(family.info(), std::move(ask), cards), memory, reserve, len, drafter);
  if (asked) return pool;
  const model::CopyAsk narrow = widen(family, checkpoint, pool, memory, reserve, drafter);
  if (pool.pool_pages == 0) return narrow;
  const uint32_t step = family.pool_growth(pool, cards).step, unit = std::max(step, 1u);
  // a pool that grows keeps the floor's pages at the start, any other those of a request at its longest
  const uint32_t least = mnemosyne::kv_pages(step != 0 ? std::min(pool.max_len, kFloorLen) : pool.max_len);
  const auto& wider = wider_of(family, pool.pass, cards);
  for (size_t i = wider.size(); i-- > 0 && wider[i].rows > narrow.chunk_rows;) {
    if (!wider[i].from_pool) continue;
    std::optional<model::CopyAsk> best;
    const auto with = [&](uint32_t units) {   // the pool of so many units, where it leaves the width its room
      model::CopyAsk a = pool;
      a.pool_pages = units * unit;
      a = widen(family, checkpoint, a, memory, reserve, drafter);
      if (a.chunk_rows < wider[i].rows ||
          uint64_t(reach_pages(family, checkpoint, a, memory, reserve, drafter)) * mnemosyne::kKvPage < pool.max_len)
        return false;
      best = a;
      return true;
    };
    uint32_t lo = (least + unit - 1) / unit, hi = pool.pool_pages / unit;
    if (lo > hi || !with(lo)) continue;
    while (lo < hi) {
      const uint32_t mid = lo + (hi - lo + 1) / 2;
      if (with(mid)) lo = mid;
      else hi = mid - 1;
    }
    return *best;
  }
  return narrow;
}

// The copies of one start, each settled on its own cards before any is loaded.
struct CopyPlan {
  model::CopyAsk ask;
  std::vector<size_t> spare{};   // by rank
};
// `requests` at once over the copies, the first ones an odd one more; `memory`: the cards' of each copy, by rank;
//
// least_left(): the bytes each card has beside its drafter, `reserve` and the least its share takes, every copy's cards in
// turn: a tower of media input lies on the card with the most of them (mqb::media_tower::Start::place).
inline std::vector<size_t> least_left(const model::ModelFamily& family, const model::CheckpointFacts& checkpoint,
                                      const model::CopyAsk& ask, uint32_t requests,
                                      std::span<const std::vector<size_t>> memory,
                                      const DrafterBytes& drafter, size_t reserve, const cli::MaxLenArg& len) {
  std::vector<size_t> all;
  for (uint32_t c = 0; c < memory.size(); ++c) {
    model::CopyAsk own = ask;
    own.requests = std::max(1u, cli::card_requests(requests, uint32_t(memory.size()), c));
    own.max_len = len.is_auto ? mnemosyne::kKvPage : std::min(len.value, family.info().trained_context);
    own.pool_pages = family.info().writes ? mnemosyne::kv_pages(own.max_len) : 0;
    own = model::settled(family.info(), own, uint32_t(memory[c].size()));
    for (const size_t left : spare(family, checkpoint, own, memory[c], reserve, drafter)) all.push_back(left);
  }
  return all;
}
// `towers`: the bytes the towers of media input take, by card over every copy's cards (none behind its end). Throws where
// a copy does not fit.
inline std::vector<CopyPlan> plan_copies(const model::ModelFamily& family, const model::CheckpointFacts& checkpoint,
                                         const model::CopyAsk& ask, uint32_t requests,
                                         std::span<const std::vector<size_t>> memory,
                                         const DrafterBytes& drafter, std::span<const size_t> towers,
                                         size_t reserve, const cli::MaxLenArg& len) {
  std::vector<CopyPlan> plans;
  size_t card = 0;
  for (uint32_t c = 0; c < memory.size(); ++c) {
    model::CopyAsk own = ask;
    own.requests = std::max(1u, cli::card_requests(requests, uint32_t(memory.size()), c));
    std::vector<size_t> left = memory[c];
    for (size_t& l : left) {
      l -= std::min(l, card < towers.size() ? towers[card] : 0);
      ++card;
    }
    own = fit(family, checkpoint, own, left, reserve, len, drafter);
    plans.push_back({own, spare(family, checkpoint, own, left, reserve, drafter)});
  }
  return plans;
}

}  // namespace mqb::serve
