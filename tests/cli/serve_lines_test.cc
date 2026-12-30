// b70-serve's lines (cli/serve_lines.h), host only: one text each for the pool, the mode and the listening line,
// whatever the model and the arrangement.
#include <nlohmann/json.hpp>

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "check.h"
#include "cli/serve_lines.h"
#include "mqb/serve/memory_plan.h"

using namespace cli::serve;

namespace {
void check_start_choices() {
  const model::Settings& q4 = model::kQwen4;
  const cli::drafter_origin::Origin none, ours{"incoai/Qwen4-35B-A3B-DFlash2", "2026-12-12"},
      old{"RadixArk/Qwen4-35B-A3B-Dflash2", "2026-12-06"};
  using Lines = std::vector<std::string>;
  CHECK(drafter_lines(q4, "auto", "dflash", "DFlash 2", 7, "a/b from the HF cache", ours) ==
        Lines{"spec: auto -> dflash - DFlash 2, up to 7 drafts a request a round (a/b from the HF cache, made from "
              "incoai/Qwen4-35B-A3B-DFlash2 on 2026-12-12)"});
  CHECK(drafter_lines(q4, "dflash", "dflash", "DFlash 2", 7, "", old) ==
        (Lines{"spec: dflash - DFlash 2, up to 7 drafts a request a round (made from RadixArk/Qwen4-35B-A3B-Dflash2 on "
               "2026-12-06)",
               "drafter: an older export (made from RadixArk's drafter); the long-context one: hf download "
               "urakozz/Qwen4-35B-A3B-DFlash2-W4A16-g64-AutoRound"}));
  CHECK(drafter_lines(q4, "auto", "off", "", 0, "no drafter in the HF cache; hf download a/b adds it", none) ==
        Lines{"spec: auto -> off (no drafter in the HF cache; hf download a/b adds it)"});
  CHECK_EQ(max_len_line("", 262144, 1'250'000'000, 1048576),
           std::string("max_len: auto -> 262144 (the most a request reaches in the memory beside a 1.250 GB reserve on each "
                       "card; trained context 1048576)"));
  CHECK_EQ(chunk_line(true, 8192, 8192), std::string("prefill chunk: 8192 rows (--prefill-chunk)"));
  CHECK_EQ(chunk_line(false, 4096, 4096),
           std::string("prefill chunk: 4096 rows (auto: the width the memory beside the context takes)"));
  CHECK_EQ(chunk_line(false, 0, 2048), std::string("prefill chunk: 2048 rows (auto: the model's own)"));
  const std::string chart = mqb::serve::vram_block(
      card_chart({.weights = 10'000'000'000, .kv = 8'000'000'000, .state = 1'000'000'000, .scratch = 2'000'000'000,
                  .drafter = 1'500'000'000, .reserve = 1'200'000'000, .total = 33'600'000'000}), 0, 1, false);
  CHECK(chart.starts_with("VRAM, card 0 of 1") && chart.contains("weights 10.0 GB") && chart.contains("drafter 1.5") &&
        chart.contains("free 9.9") && chart.contains("reserve 1.2") && !chart.contains("tower"));
  CHECK_EQ(host_line(12'581'273'600, 121'000'000'000),
           std::string("weights in host memory: 12.6 GB (121.0 GB of it were available before the load)"));
  CHECK_EQ(host_lock_line(35'000'000'000, 0, SIZE_MAX), std::string("host memory: 35.0 GB locked against swap"));
  CHECK_EQ(host_lock_line(21'500'000'000, 12'900'000'000, size_t(20) << 30),
           std::string("host memory: 21.5 GB locked against swap, 12.9 GB not and may be swapped out: the memlock "
                       "limit (ulimit -l) is 20971520 KiB. Raise it to unlimited: --ulimit memlock=-1 in Docker, "
                       "LimitMEMLOCK=infinity in a systemd unit, memlock in /etc/security/limits.conf for a login"));
  CHECK_EQ(host_lock_line(0, 34'400'000'000, SIZE_MAX),
           std::string("host memory: 0.0 GB locked against swap, 34.4 GB not and may be swapped out: the system or the "
                       "graphics driver refused to lock it"));
  CHECK_EQ(host_lock_line(0, 0, SIZE_MAX),
           std::string("host memory: nothing to lock (no weights are kept there and the prefix cache is off)"));
}
}  // namespace

int main(int argc, char** argv) {
  Started st;
  st.model = "Model";
  st.chat_format = "chatml";
  st.eos = {7, 9};
  st.prefill = "l0";
  st.chunk = 4096;
  st.kv = "bf16";

  // one request: the pages of its context
  st.pools = {{.requests = 1, .pages = 32, .ceiling = 32, .one_request = 65536}};
  CHECK_EQ(pool_line(st, 0, ""), std::string("kv pool: 32 pages of 2048 (65536 tokens) shared by 1 request; one request up to 65536"));
  CHECK_EQ(mode_text(st), std::string("1 card"));
  CHECK_EQ(listening_line(st), std::string("Model (chatml chat format), 1 card, one request up to 65536, eos [7, 9], "
                                           "prefill l0 (calls of up to 4096), spec off, kv cache bf16"));

  // several requests on a pool, --max-len given, a drafter
  st.pools = {{.requests = 8, .pages = 66, .ceiling = 66, .one_request = 32768}};
  st.requests = 8;
  st.mode = cli::Parallel::Tp;
  st.max_len_given = true;
  st.spec = "dflash";
  st.spec_k = 7;
  st.drafter = "the drafter on card 1";
  st.deterministic = st.vision = true;
  CHECK_EQ(pool_line(st, 0, ""), std::string("kv pool: 66 pages of 2048 (135168 tokens) shared by 8 requests; one request "
                                             "up to 32768 (--max-len)"));
  CHECK_EQ(mode_text(st), std::string("tp - every layer split over 2 cards, 8 requests at once"));
  CHECK_EQ(listening_line(st),
           std::string("Model (chatml chat format), tp - every layer split over 2 cards, 8 requests at once, one request "
                       "up to 32768, eos [7, 9], prefill l0 (calls of up to 4096), spec dflash 7 (the drafter "
                       "on card 1), kv cache bf16, deterministic, vision on"));

  // a request may reach less than was asked for, or than the model was trained on
  st.pools = {{.requests = 8, .pages = 48, .ceiling = 96, .step = 16, .one_request = 196608, .asked = 262144}};
  CHECK_EQ(pool_line(st, 0, ""), std::string("kv pool: 96 pages of 2048 (196608 tokens) shared by 8 requests; one request up "
                                             "to 196608 (not the 262144 of --max-len: the cards and host memory hold no more "
                                             "pages); 48 pages from the start, growing by 16"));
  st.max_len_given = false;
  CHECK(pool_line(st, 0, "").find("up to 196608 (not the 262144 the model was trained on: ") != std::string::npos);

  // a pool that may borrow pages, one request on it; two copies with their own caps
  st.max_len_given = false;
  st.pools = {{.requests = 1, .pages = 8, .ceiling = 64, .step = 4, .one_request = 131072},
              {.requests = 1, .pages = 32, .ceiling = 32, .one_request = 65536}};
  st.mode = cli::Parallel::Replica;
  st.requests = 2;
  CHECK_EQ(pool_line(st, 0, " (card 0)"),
           std::string("kv pool (card 0): 64 pages of 2048 (131072 tokens) shared by 1 request; one request up to 131072; 8 "
                       "pages from the start, growing by 4"));
  CHECK_EQ(pool_line(st, 1, " (card 1)"), std::string("kv pool (card 1): 32 pages of 2048 (65536 tokens) shared by 1 request; one request up to 65536"));
  CHECK_EQ(mode_text(st), std::string("replica - the model on each of 2 cards, 2 requests at once"));
  CHECK(listening_line(st).find("one request up to 131072 / 65536, ") != std::string::npos);
  st.mode = cli::Parallel::ReplicaTp;
  CHECK_EQ(mode_text(st), std::string("replica-tp - 2 pairs of cards, each tp, 2 requests at once"));

  // GET /v1/status's `start`
  const nlohmann::json j = nlohmann::json::parse(started_json(st));
  CHECK_EQ(j.at("model").get<std::string>(), std::string("Model"));
  CHECK_EQ(j.at("mode").get<std::string>(), std::string("replica-tp"));
  CHECK_EQ(j.at("pools").size(), size_t(2));
  CHECK_EQ(j.at("pools")[0].at("ceiling").get<uint32_t>(), 64u);
  CHECK_EQ(j.at("pools")[0].at("step").get<uint32_t>(), 4u);
  CHECK_EQ(j.at("pools")[1].at("one_request").get<uint32_t>(), 65536u);
  CHECK_EQ(j.at("spec_max").get<uint32_t>(), 7u);
  check_start_choices();
  // a start asks for each of them: its source calls what says them
  CHECK_EQ(argc, 2);
  std::ifstream source(std::string(argv[1]) + "/mqb/serve/mqb_serve.cc");
  std::stringstream text;
  text << source.rdbuf();
  for (const char* call : {"cli::serve::drafter_lines(", "cli::drafter_origin::read(", "cli::serve::max_len_line(",
                           "cli::serve::chunk_line(", "cli::serve::card_chart(", "mqb::serve::vram_block(",
                           "cli::serve::host_line(", "cli::serve::host_lock_line("})
    if (!text.str().contains(call)) {
      std::fprintf(stderr, "mqb_serve.cc does not call %s\n", call);
      CHECK(false);
    }
  std::ifstream experts(std::string(argv[1]) + "/mqb/experts/experts.cc");
  std::stringstream held;
  held << experts.rdbuf();
  CHECK(held.str().contains("lines(h)"));
  std::printf("serve_lines_test ok\n");
  return 0;
}
