// The server's prompts beside each other: two requests' prompts are encoded at the same moment on their own threads,
// and the requests still reach the engine in the order they arrived - the first one's prompt takes longer to encode
// than the second one's whole request would.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "check.h"
#include "mqb/chat/dialects/qwen_xml.h"
#include "server/engine_slots.h"
#include "server/mock.h"
#include "server/server.h"

namespace {

// A prompt with the word "slow" takes 400 ms to encode; `most`: the most encodes at one moment.
struct SlowTok : MockTok {
  std::atomic<int> inside{0}, most{0};
  std::vector<uint32_t> encode(std::string_view text) override {
    const int now = ++inside;
    int seen = most.load();
    while (now > seen && !most.compare_exchange_weak(seen, now)) {
    }
    if (text.find("slow") != std::string_view::npos) std::this_thread::sleep_for(std::chrono::milliseconds(400));
    std::vector<uint32_t> ids = MockTok::encode(text);
    --inside;
    return ids;
  }
};

// The prompts in the order the engine read them.
struct OrderEngine : MockEngine {
  std::mutex mu;
  std::vector<std::vector<uint32_t>> prompts;
  void prefill(std::span<const uint32_t> ids) override {
    {
      const std::lock_guard<std::mutex> lock(mu);
      prompts.emplace_back(ids.begin(), ids.end());
    }
    MockEngine::prefill(ids);
  }
};

}  // namespace

int main() {
  SlowTok tok;
  MockTemplate tmpl;
  OrderEngine engine;
  EngineSlots slots{engine};
  server::Options options;
  options.chat_format = &mqb::chat::qwen_xml();
  options.host = "127.0.0.1";
  options.port = 0;
  options.served_model = "m";
  options.eos_ids = {248046};
  server::Server server({tok, tmpl}, options, slots);
  CHECK(server.start());
  const auto post = [&](const std::string& prompt) {
    httplib::Client client("127.0.0.1", server.bound_port());
    client.set_read_timeout(60, 0);
    const nlohmann::json body = {{"model", "m"}, {"prompt", prompt}, {"max_tokens", 2}};
    const auto response = client.Post("/v1/completions", body.dump(), "application/json");
    CHECK(response);
    CHECK_EQ(response->status, 200);
  };
  for (int round = 0; round < 3; ++round) {
    {
      const std::lock_guard<std::mutex> lock(engine.mu);
      engine.prompts.clear();
    }
    tok.most = 0;
    std::thread first([&] { post("slow first request"); });
    std::this_thread::sleep_for(std::chrono::milliseconds(100));   // the first one is encoding
    std::thread second([&] { post("quick second request"); });
    first.join();
    second.join();
    const std::lock_guard<std::mutex> lock(engine.mu);
    CHECK_EQ(engine.prompts.size(), size_t(2));
    CHECK(engine.prompts[0] == tok.encode("slow first request"));      // the order of arrival
    CHECK(engine.prompts[1] == tok.encode("quick second request"));
    CHECK(tok.most.load() >= 2);   // the second prompt was encoded while the first one still was
  }
  server.stop();
  std::printf("arrival_order_test: ok\n");
  return 0;
}
