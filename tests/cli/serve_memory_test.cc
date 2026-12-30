// What b70-serve's start decides about memory from the resolved --parallel mode and the request count, on the host
// (cli/serve_memory.h, cli/pipeline_args.h): a card's and a pair's share of the requests, and whether
// the disk tier keys its entries apart.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>

#include "check.h"
#include "cli/pipeline_args.h"
#include "cli/serve_memory.h"
#include "mqb/serve/memory_plan.h"

namespace {

using cli::Parallel;

// A card's share: every spelling the starts used gives the same numbers.
void check_card_requests() {
  for (uint32_t n = 1; n <= 32; ++n) {
    // replica: card 0 the odd one
    CHECK_EQ(cli::card_requests(n, 2, 0), n / 2 + n % 2);
    CHECK_EQ(cli::card_requests(n, 2, 0), (n + 1) / 2);
    CHECK_EQ(cli::card_requests(n, 2, 1), n / 2);
    for (uint32_t i = 0; i < 2; ++i) CHECK_EQ(cli::card_requests(n, 2, i), (n + 1 - i) / 2);
    CHECK_EQ(cli::card_requests(n, 2, 0) + cli::card_requests(n, 2, 1), n);
    // replica-tp: the fullest pair's, and one pair holds them all
    CHECK_EQ(cli::per_pair_requests(n, 2), (n + 1) / 2);
    CHECK_EQ(cli::per_pair_requests(n, 1), n);
    CHECK_EQ(cli::card_requests(n, 1, 0), n);
    // any number of cards: every request on one card, no card more than one above another
    for (uint32_t cards = 1; cards <= 4; ++cards) {
      uint32_t sum = 0, most = 0, least = n;
      for (uint32_t i = 0; i < cards; ++i) {
        const uint32_t r = cli::card_requests(n, cards, i);
        sum += r;
        most = std::max(most, r);
        least = std::min(least, r);
        if (i > 0) CHECK(r <= cli::card_requests(n, cards, i - 1));
      }
      CHECK_EQ(sum, n);
      CHECK(most - least <= 1);
    }
  }
}

// The disk tier's own key where a pair splits every layer.
void check_modes() {
  CHECK(!cli::serve::tp_layout(Parallel::One));
  CHECK(cli::serve::tp_layout(Parallel::Tp));
  CHECK(!cli::serve::tp_layout(Parallel::Replica));
  CHECK(cli::serve::tp_layout(Parallel::ReplicaTp));
  CHECK(!cli::serve::tp_layout(Parallel::Auto));   // never passed: the starts resolve the mode first
}

// A pool's shape, as every planner returns it and an engine takes it (mqb::serve::pool_problem).
void check_shapes() {
  using mqb::serve::PoolShape;
  const auto ok = [](const PoolShape& s) { return mqb::serve::pool_problem(s).empty(); };
  CHECK(ok({2, 16, 4096}));                    // 16 pages from the start, no growth
  CHECK(ok({1, 2, 4096}));                     // one request on a pool
  CHECK(ok(mqb::serve::one_request(4096)));       // one request: the pages of its cap
  CHECK(ok(mqb::serve::one_request(4352)));       // the last page ends at the cap
  CHECK(!ok({1, 0, 4096}));                    // no pool without pages
  CHECK(ok({16, 256, 524288, 512, 32}));       // grows from 256 to 512 pages by 32
  CHECK(ok({4, 300, 4096, 300, 0}));           // a ceiling at the start: no growth
  CHECK(ok({4, 300, 4096, 300, 32}));          // the same, its segment named
  CHECK(ok({2, 8, 16384}) && !ok({2, 7, 16384}));              // one request at its cap needs 8 pages
  CHECK(ok({2, 4, 16384, 8, 4}));                              // the cap is held once the pool has grown
  CHECK(!ok({0, 16, 4096}));                   // no request
  CHECK(!ok({2, 16, 0}));                      // no cap
  CHECK(!ok({2, 0, 4096}));                    // several requests need pages
  CHECK(!ok({1, 0, 0}));
  CHECK(!ok({2, 16, 4096, 8, 4}));             // starts above its ceiling
  CHECK(!ok({2, 16, 4096, 48, 0}));            // grows without a segment
  CHECK(!ok({2, 16, 4096, 40, 32}));           // 24 pages are no whole segment of 32
  CHECK(!ok({2, 16, 4096, 0, 32}));            // a segment and no ceiling
  for (uint32_t pages : {1u, 16u, 256u})
    for (uint32_t grow : {0u, 1u, 3u}) {
      const PoolShape s{4, pages, 2048, pages + grow * 32, grow ? 32u : 0u};
      CHECK(ok(s));
      CHECK_EQ(s.most(), pages + grow * 32);
      CHECK_EQ(s.positions(), uint64_t(pages + grow * 32) * 2048);
    }
  CHECK_EQ((PoolShape{2, 16, 4096}).most(), 16u);   // no ceiling named: the pool's pages
  bool threw = false;
  try {
    mqb::serve::check(PoolShape{2, 7, 16384});
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);
}

}  // namespace

int main() {
  check_card_requests();
  check_modes();
  check_shapes();
  std::printf("serve_memory_test: OK\n");
  return 0;
}
