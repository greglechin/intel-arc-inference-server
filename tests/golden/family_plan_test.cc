// What a start takes of its cards, as mqb::serve::plan_copies answers b70-serve before anything is loaded, whatever the model.
// No card: the checkpoint's own description is read, no weight.
//   family_plan_test <snapshot> [--memory GB of a card] and family_run.h's options (a drafter, options of the model)
// For every number of cards of a copy, prompt pass and K/V form the model has, and 1, 2, 4 ... requests up to its most:
//   - a start with --max-len auto fits where the plain start on as many cards does: no option takes a start away, and
//     the length does not fall under the floor where the plain start reaches it
//   - at the length it settled on, and at the whole trained context for every request, the plan is made of whole pages:
//     a page more costs every card its K/V and, beside it, at most the requests' tables of pages; a model that does
//     not write has no pages and no K/V
//   - the plan of every card, at every length, holds the int8 weights of the products the model names for the pass, no
//     others and none missing (FamilyInfo::int8_products)
//   - a prompt chunk's width that takes its room from the pool leaves a request as many positions
//   - the prompt pass starts on every K/V form the model has, asked for by its flag, but for a form its settings bind the
//     int8 pass away from: that start is refused by their reason
//   - with the image tower on the first card it starts too. It has fewer positions or pages by no more than the tower's
//     memory holds (and a loan, where the model lends the pool its last pages), and the second of two copies, whose cards have no tower, is planned as without one
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "check.h"
#include "cli/serve_flags.h"
#include "golden/family_run.h"
#include "mqb/media_tower/units.h"

int main(int argc, char** argv) {
  using namespace family;
  double gb = 32.53;
  const Args args(argc, argv, [&](int& i) {
    if (std::string(argv[i]) != "--memory" || i + 1 >= argc) return false;
    gb = std::stod(argv[++i]);
    return true;
  });
  const std::string dir = snapshot_of(args);
  const cli::Checkpoint checkpoint(dir);
  const model::ModelFamily& model = family_of(args, checkpoint);
  const model::FamilyInfo& info = model.info();
  const std::vector<model::CopyAsk::Option> options = options_of(args);
  const mqb::serve::FamilyDrafter drafter = drafter_of(args, info);
  const size_t reserve = size_t(mqb::serve::kDefaultReserveGb * 1e9);
  // the tower at b70-serve's own largest image, where the checkpoint holds one
  size_t tower = 0;
  if (const auto units = model.media({.dir = dir, .served = dir, .bounds = {.most = cli::serve::Flags{}.vision_max_pixels.value}}))
    tower = units->memory().weights + units->memory().scratch;
  std::printf("%s: the image tower %.2f GB\n", std::string(info.name).c_str(), tower / 1e9);

  // the forms a user may choose between; a model with none has one of its own, whatever is asked
  std::vector<model::KvForm> forms(info.kv_forms.begin(), info.kv_forms.end());
  const bool chooses = !forms.empty();
  if (!chooses) forms.push_back(model::KvForm::Bf16);
  const auto& int8_line = info.settings->prompt.int8;
  uint32_t bad = 0, starts = 0;
  for (const uint32_t cards : info.settings->cards()) {
    const auto settle = [&](model::PromptPass pass, model::KvForm kv, uint32_t requests, uint32_t copies, size_t beside,
                            uint32_t rows = 0) {
      model::CopyAsk ask{.kv = kv, .pass = pass, .media = beside != 0, .options = options};
      ask.chunk_rows = rows;
      drafter.into(ask);
      const std::vector<std::vector<size_t>> memory(copies, std::vector<size_t>(cards, size_t(gb * 1e9)));
      try {
        return mqb::serve::plan_copies(model, checkpoint.facts(), ask, requests * copies, memory,
                                [&](const model::CopyAsk& a, uint32_t n) { return drafter.bytes(model, checkpoint.facts(), a, n); },
                                std::span(&beside, 1), reserve, cli::MaxLenArg{.is_auto = true});
      } catch (const std::exception& e) {
        std::printf("  %s\n", e.what());
        return std::vector<mqb::serve::CopyPlan>{};
      }
    };
    const std::vector<mqb::serve::CopyPlan> plain = settle(info.passes[0], forms[0], 1, 1, 0);
    if (plain.empty()) {
      std::printf("%u card%s of %.2f GB: no start\n", cards, cards == 1 ? "" : "s", gb);
      continue;
    }
    const uint32_t floor = std::min(mqb::serve::kFloorLen, plain[0].ask.max_len);
    for (const model::PromptPass pass : info.passes)
      for (const model::KvForm kv : forms) {
        const bool int8 = pass == model::PromptPass::L0Int8;
        if (chooses) {
          const std::string flag = kv == model::KvForm::Int8 ? "int8" : "bf16";
          const model::Int8Cache* const bound = int8 && int8_line && int8_line->cache ? &*int8_line->cache : nullptr;
          std::string refused;
          try {
            CHECK(mqb::serve::kv_form(info, pass, flag) == kv);
          } catch (const std::exception& e) {
            refused = e.what();
          }
          if (bound && bound->form != kv) {
            std::printf("%u card%s: %s\n", cards, cards == 1 ? "" : "s", refused.c_str());
            CHECK(refused.contains(bound->reason));
            continue;
          }
          if (!refused.empty()) {
            std::printf("%u card%s: %s  FAIL\n", cards, cards == 1 ? "" : "s", refused.c_str()), ++bad;
            continue;
          }
        }
        for (uint32_t requests = 1; requests <= info.requests_a_card * cards; requests *= 2) {
          ++starts;
          const std::vector<mqb::serve::CopyPlan> start = settle(pass, kv, requests, 1, 0);
          std::printf("%u card%s, %s pass, %s K/V, %2u requests: ", cards, cards == 1 ? "" : "s", int8 ? "int8" : "l0",
                      kv == model::KvForm::Int8 ? "int8" : "bf16", requests);
          if (start.empty()) {
            std::printf("no start  FAIL\n"), ++bad;
            continue;
          }
          const model::CopyAsk& ask = start[0].ask;
          bool ok = ask.max_len >= floor;
          size_t page = 0;
          for (uint32_t r = 0; r < cards; ++r) {
            const auto at = [&](uint32_t len, uint32_t pages) {
              model::CopyAsk a = ask;
              a.max_len = len, a.pool_pages = pages;
              return model.plan(checkpoint.facts(), a, r, cards);
            };
            const uint32_t all = info.writes ? mqb::mnemosyne::kv_pages(info.trained_context) * requests : 0;
            const model::FamilyCard::Memory here = at(ask.max_len, ask.pool_pages);
            const model::FamilyCard::Memory whole = at(info.trained_context, all),
                                            more = info.writes ? at(info.trained_context, all + 1) : whole;
            page = more.kv - whole.kv;
            for (const model::FamilyCard::Memory* const m : {&here, &whole, &more})
              if (m->int8 != model::int8_products(info, pass, cards)) {
                std::printf("[card %u: other products in int8 than the model names] ", r);
                ok = false;
              }
            const size_t beside = (mqb::serve::total(more) - more.kv + more.host) - (mqb::serve::total(whole) - whole.kv + whole.host);
            ok = ok && (page > 0) == info.writes && whole.kv >= page * all && here.kv >= page * ask.pool_pages;
            if (beside > 64 * requests) {
              std::printf("[card %u: %zu bytes a page beside its K/V] ", r, beside);
              ok = false;
            }
            if (r == 0)
              std::printf("%7u positions, %4u pages, prompt scratch %5u rows; weights %.2f, K/V %.2f, state %.2f, scratch %.2f GB",
                          ask.max_len, ask.pool_pages, ask.chunk_rows, here.weights / 1e9, here.kv / 1e9, here.state / 1e9, here.scratch / 1e9);
          }
          // a width that takes its room from the pool: a request reaches as far as with the narrow one
          for (const model::CutWidth& w : mqb::serve::wider_of(model, pass, cards)) {
            if (!w.from_pool) continue;
            const std::vector<mqb::serve::CopyPlan> narrow = settle(pass, kv, requests, 1, 0, w.over);
            if (narrow.empty()) continue;
            std::printf("; %u pages at %u rows", narrow[0].ask.pool_pages, w.over);
            ok = ok && ask.max_len == narrow[0].ask.max_len && ask.pool_pages <= narrow[0].ask.pool_pages;
          }
          if (tower != 0) {
            // at one width of a prompt's chunks, which else follows what each start leaves
            uint32_t rows = 0;
            for (const model::CutWidth& w : mqb::serve::wider_of(model, pass, cards))
              if (w.from_pool && rows == 0) rows = w.over;
            const std::vector<mqb::serve::CopyPlan> with = settle(pass, kv, requests, 2, tower, rows);
            const std::vector<mqb::serve::CopyPlan> images = settle(pass, kv, requests, 1, 1, rows);   // the image rows' own builds
            if (with.empty() || images.empty()) {
              ok = false;
              std::printf("; no start with the tower");
            } else {
              // the pages a pool comes to, with those its model lends it out of what the plan leaves
              const uint32_t loan = model.pool_growth(images[0].ask, cards).step;
              const auto most = [&](const mqb::serve::CopyPlan& p) {
                return p.ask.pool_pages + (loan != 0 ? uint32_t(std::ranges::min(p.spare) / page) / loan * loan : 0);
              };
              const uint32_t a = most(with[0]), b = most(with[1]), c = most(images[0]);
              const uint32_t rounded = std::max(loan, model.pool_growth(with[0].ask, cards).step);   // it may give up to one
              std::printf("; with the tower %u, %u pages", with[0].ask.max_len, a);
              ok = ok && with[0].ask.max_len >= floor && a <= c && a + tower / page + 2 + rounded >= c && b == c &&
                   with[1].ask.max_len == images[0].ask.max_len;
            }
          }
          std::printf("%s\n", ok ? "" : "  FAIL");
          bad += !ok;
        }
      }
  }
  std::printf("%s: %u starts, %u of them wrong\n", std::string(info.name).c_str(), starts, bad);
  CHECK(starts != 0);
  CHECK_EQ(bad, 0u);
}
