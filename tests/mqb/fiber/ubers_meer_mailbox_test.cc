// UbersMeerFiber::Mailbox (mqb/fiber/ubers_meer_mailbox.h) on the Level Zero driver that is not there, for copies
// of 1, 2, 4 and 8 cards and two boxes. No card.
//   - every ordered pair of cards has a landing a box: what card s's sender writes for card t is the landing card t
//     reads card s from; a card has cards - 1 of each
//   - no two ends lie on the same bytes, a landing starts on a page, and a card's memory is what the plan gives
//     (UbersMeerFiber::mailbox_bytes): one allocation a card
//   - the failure words: a list reports them to host memory, failed() reads the first failure, zero() clears them and
//     fills the card's memory (the stand-in keeps what a small copy or fill leaves in card memory)
//   - one card: no memory, no landing, nothing crosses, nothing is reported
//   - the rounds of a wait are the kernels' table, or a test's limit
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/ze_null.h"
#include "mqb/fiber/ubers_meer_mailbox.h"

namespace {
using mqb::fiber::UbersMeerFiber;
using Mailbox = UbersMeerFiber::Mailbox;

bool has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

void test(std::span<l0::Context* const> ctxs) {
  const uint32_t n = uint32_t(ctxs.size());
  const std::array<UbersMeerFiber::Box, 2> boxes{
      UbersMeerFiber::Box{"resid", 8, 10000, 640, 4096},   // a landing of three pages, counters, an own part
      UbersMeerFiber::Box{"word", 8, 256, 0, 0},           // a landing alone
  };
  ze_null::clear();
  Mailbox mail(ctxs, boxes);
  const size_t plan = UbersMeerFiber::mailbox_bytes(boxes, n);

  if (n == 1) {
    CHECK_EQ(plan, size_t(0));
    const Mailbox::Ends e = mail.at(0, 0);
    CHECK(!e.crosses());
    CHECK(e.in.empty() && e.send_ctr == nullptr && e.state == nullptr);
    CHECK_EQ(e.seat.cards, 1u);
    CHECK(!mail.failed(0));
    CHECK(!has(ze_null::record(), "alloc"));
    return;
  }
  // box 0: its landings of three pages each, two counters, the own part; box 1 starts on the next page
  CHECK_EQ(plan, UbersMeerFiber::mailbox_up((n - 1) * 12288 + 2 * 640 + 4096, 4096) + (n - 1) * 4096);
  // one allocation of the plan's bytes a card
  for (uint32_t r = 0; r < n; ++r)
    CHECK(has(ze_null::stream(r), "alloc c" + std::to_string(r) + ".dev") &&
          has(ze_null::stream(r), " " + std::to_string(plan) + "\n"));

  std::vector<std::vector<std::pair<uintptr_t, size_t>>> used(n);   // a card's ends as byte ranges
  for (uint32_t b = 0; b < boxes.size(); ++b) {
    for (uint32_t r = 0; r < n; ++r) {
      const Mailbox::Ends e = mail.at(r, b);
      CHECK(e.crosses());
      CHECK_EQ(e.out.size(), size_t(n - 1));
      CHECK_EQ(e.in.size(), size_t(n - 1));
      CHECK_EQ(e.seat.rank, r);
      CHECK_EQ(e.seat.cards, n);
      CHECK(e.state != nullptr);
      // the other cards in rank order: card t reads card r from the landing r writes for it
      uint32_t k = 0;
      for (uint32_t t = 0; t < n; ++t) {
        if (t == r) continue;
        const Mailbox::Ends o = mail.at(t, b);
        CHECK(e.out[k] == o.in[r < t ? r : r - 1]);
        ++k;
      }
      for (void* p : e.in) {
        CHECK_EQ(reinterpret_cast<uintptr_t>(p) % 4096, uintptr_t(0));
        used[r].push_back({reinterpret_cast<uintptr_t>(p), boxes[b].landing_bytes});
      }
      CHECK((e.send_ctr != nullptr) == (boxes[b].counter_bytes != 0));
      CHECK((e.own != nullptr) == (boxes[b].own_bytes != 0));
      if (e.send_ctr) {
        used[r].push_back({reinterpret_cast<uintptr_t>(e.send_ctr), boxes[b].counter_bytes});
        used[r].push_back({reinterpret_cast<uintptr_t>(e.take_ctr), boxes[b].counter_bytes});
      }
      if (e.own) used[r].push_back({reinterpret_cast<uintptr_t>(e.own), boxes[b].own_bytes});
    }
  }
  for (uint32_t r = 0; r < n; ++r) {
    std::sort(used[r].begin(), used[r].end());
    for (size_t i = 1; i < used[r].size(); ++i) CHECK(used[r][i - 1].first + used[r][i - 1].second <= used[r][i].first);
    CHECK(used[r].back().first + used[r].back().second - used[r].front().first <= plan);
  }

  // the failure words: a reader's kernel leaves them in the card's memory (here a copy does), a list reports them to
  // host memory, failed() reads them, zero() clears both
  for (uint32_t r = 0; r < n; ++r) CHECK(!mail.failed(r));
  l0::CmdList list = l0::CmdList::immediate(*ctxs[n - 1]);
  std::array<uint32_t, mqb::fiber::tp::kStateWords> words{};
  words[mqb::fiber::tp::kStatus] = mqb::fiber::tp::kTimeout;
  words[mqb::fiber::tp::kChunk] = 12;
  words[mqb::fiber::tp::kFailed] = 3;
  list.copy(mail.at(n - 1, 0).state, words.data(), sizeof words);
  CHECK(!mail.failed(n - 1));   // not reported yet
  ze_null::clear();
  mail.report(list, n - 1);
  CHECK(has(ze_null::stream(n - 1), "copy host"));
  const auto f = mail.failed(n - 1);
  CHECK(f.has_value());
  CHECK_EQ(f->card, n - 1);
  CHECK_EQ(f->status, uint32_t(mqb::fiber::tp::kTimeout));
  CHECK_EQ(f->chunk, 12u);
  CHECK_EQ(f->failed, 3u);
  CHECK(has(f->what(), "waited out its bound (chunk 12, 3 chunks failed)"));
  CHECK(!mail.failed(0));
  ze_null::clear();
  mail.zero();
  for (uint32_t r = 0; r < n; ++r) CHECK(has(ze_null::stream(r), "fill c" + std::to_string(r) + ".dev"));
  mail.report(list, n - 1);
  for (uint32_t r = 0; r < n; ++r) CHECK(!mail.failed(r));

  CHECK_EQ(mail.at(0, 0).rounds(mqb::fiber::tp::Wait::Word), mqb::fiber::tp::spin_rounds(mqb::fiber::tp::Wait::Word));
  mail.set_rounds(77);
  CHECK_EQ(mail.at(0, 0).rounds(mqb::fiber::tp::Wait::Word), 77u);
}
}  // namespace

int main() {
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens: a machine's card lock is not asked for
  ze_null::cards(8);
  l0::Context first(0);
  std::vector<std::unique_ptr<l0::Context>> views;
  std::vector<l0::Context*> all{&first};
  for (uint32_t r = 1; r < 8; ++r) {
    views.push_back(std::make_unique<l0::Context>(first, r));
    all.push_back(views.back().get());
  }
  for (uint32_t n : {1u, 2u, 4u, 8u}) {
    test(std::span<l0::Context* const>(all.data(), n));
    std::printf("ubers_meer_mailbox_test: %u card%s OK\n", n, n == 1 ? "" : "s");
  }
  return 0;
}
