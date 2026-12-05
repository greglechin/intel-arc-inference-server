// host only: chat requests with images through the server (server/images.h), over HTTP on mock engines that write
// what an image's rows and the positions make them write (tests/server/mock.h media_value) and a fake vision side.
// Pinned:
//
//   1. the serial server: a conversation with an image answers alike with the prefix cache on and off; the next turn
//      restores past the unchanged image, a turn with another image in its place restores no further than the
//      image's start and answers otherwise, two images in one turn; a text request after them answers as a server
//      that never saw an image (the engine's media cleared);
//   2. the same on a server of several requests (server::Scheduler over MockBatchEngine), the cache on and off;
//   3. /tokenize gives the prompt with each image's pad expanded;
//   4. refusals: image parts on a server with no vision side, and an image the vision side refuses (named, 400).
//
// usage: images_server_test
#include <array>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "check.h"
#include "server/mock.h"
#include "server/prefix_cache.h"
#include "server/server.h"
#include "server/sha256.h"

namespace {

using json = nlohmann::json;

constexpr uint32_t kPad = 248056, kStart = 248053, kEnd = 248054;

struct MallocAlloc : server::HostAlloc {
  void* alloc(size_t n) override { return std::malloc(n); }
  void free(void* p, size_t) override { std::free(p); }
};

// the Qwen4 format's pieces on the mock tokenizer: an image's markers and pad as their ids
struct PiecesTok : MockTok {
  std::vector<uint32_t> encode_pieces(const std::vector<server::PromptPiece>& pieces, bool) override {
    std::vector<uint32_t> out;
    for (const server::PromptPiece& p : pieces) {
      if (p.special && p.text == "<|vision_start|><|image_pad|><|vision_end|>") {
        out.insert(out.end(), {kStart, kPad, kEnd});
        continue;
      }
      const std::vector<uint32_t> ids = encode(p.text);
      out.insert(out.end(), ids.begin(), ids.end());
    }
    return out;
  }
};

// "data:image/png;base64,<name>": a 4 x 4 patch grid (4 tokens), 4 x 6 for names starting "wide" (6 tokens); the
// digest and every feature value from the name. Names starting "bad" are refused.
struct FakeVision : server::VisionIface {
  Image encode(const std::string& url) override {
    const std::string prefix = "data:image/png;base64,";
    if (!url.starts_with(prefix)) throw std::invalid_argument("not a data URL");
    const std::string name = url.substr(prefix.size());
    if (name.starts_with("bad")) throw std::invalid_argument("cannot decode '" + name + "'");
    Image im;
    im.grid_t = 1;
    im.grid_h = 4;
    im.grid_w = name.starts_with("wide") ? 6 : 4;
    im.digest = server::sha256(name.data(), name.size());
    const size_t tokens = im.grid_h * im.grid_w / 4;
    std::vector<uint16_t> f(tokens * kMockHidden);
    for (size_t i = 0; i < f.size(); ++i) f[i] = uint16_t(im.digest[i % 32] * 131 + i);
    im.features = std::make_shared<const std::vector<uint16_t>>(std::move(f));
    return im;
  }
  uint32_t pad_id() const override { return kPad; }
  uint32_t merge() const override { return 2; }
};

struct Reply {
  int status = 0;
  std::string error;
  uint32_t cached = 0, prompt_tokens = 0;
  std::vector<uint32_t> prompt_ids, out_ids;
};

struct Fixture {
  // cache_bytes 0: the cache off. `batch`: a server of several requests over it.
  explicit Fixture(size_t cache_bytes, bool vision = true, server::BatchEngineIface* batch = nullptr) {
    for (int i = 0; i < 24; ++i) engine.words.push_back(tok.id_of("w" + std::to_string(i)));
    options.host = "127.0.0.1";
    options.port = 0;
    options.served_model = "mock-model";
    options.eos_ids = {248046};
    options.chat_format = server::ChatFormat::qwen4();
    options.prefix_cache_bytes = cache_bytes;
    options.prefix_alloc = &alloc;
    options.prefix_split_last = true;
    if (vision) options.vision = std::make_shared<FakeVision>();
    server = std::make_unique<server::Server>(server::Deps{tok, tmpl, engine}, options, batch);
    CHECK(server->start());
  }
  ~Fixture() { server->stop(); }

  Reply post(const std::string& route, const json& body) {
    httplib::Client client("127.0.0.1", server->bound_port());
    const auto response = client.Post(route, body.dump(), "application/json");
    CHECK(response);
    Reply r;
    r.status = response->status;
    const json j = json::parse(response->body);
    if (r.status != 200) {
      r.error = j.at("error").at("message").get<std::string>();
    } else if (route == "/tokenize") {
      r.prompt_ids = j.at("tokens").get<std::vector<uint32_t>>();
    } else {
      r.cached = j.at("usage").at("prompt_tokens_details").at("cached_tokens").get<uint32_t>();
      r.prompt_tokens = j.at("usage").at("prompt_tokens").get<uint32_t>();
      r.prompt_ids = j.at("prompt_token_ids").get<std::vector<uint32_t>>();
      r.out_ids = j.at("choices").at(0).at("token_ids").get<std::vector<uint32_t>>();
    }
    return r;
  }
  Reply chat(const json& messages, uint32_t max_tokens = 8) {
    return post("/v1/chat/completions", {{"model", "mock-model"}, {"messages", messages}, {"max_tokens", max_tokens},
                                         {"return_token_ids", true},
                                         {"chat_template_kwargs", {{"enable_thinking", false}}}});
  }

  PiecesTok tok;
  MockTemplate tmpl;
  StateMockEngine engine;
  MallocAlloc alloc;
  server::Options options;
  std::unique_ptr<server::Server> server;
};

json image(const std::string& name) {
  return {{"type", "image_url"}, {"image_url", {{"url", "data:image/png;base64," + name}}}};
}
json text(const std::string& t) { return {{"type", "text"}, {"text", t}}; }
json turn(const std::string& role, const json& content) { return {{"role", role}, {"content", content}}; }

// the index of the first pad and one past the last
std::array<size_t, 2> pads(const std::vector<uint32_t>& ids) {
  size_t first = ids.size(), last = 0;
  for (size_t i = 0; i < ids.size(); ++i)
    if (ids[i] == kPad) {
      first = std::min(first, i);
      last = i + 1;
    }
  return {first, last};
}

// The same conversation on servers with the cache on and off (and a fresh server for the text request after the
// images); each pair must answer alike.
void conversation(Fixture& on, Fixture& off, Fixture& fresh, const char* what) {
  const auto both = [&](const json& messages) {
    const Reply a = on.chat(messages), b = off.chat(messages);
    CHECK_EQ(a.status, 200);
    CHECK_EQ(b.status, 200);
    CHECK(a.prompt_ids == b.prompt_ids);
    CHECK(a.out_ids == b.out_ids);
    CHECK_EQ(b.cached, 0u);
    return a;
  };
  const json system = turn("system", "you look at pictures and say what is in them in a few words please");
  json conv = json::array({system, turn("user", json::array({text("look at this"), image("cat"), text("what is it")}))});
  const Reply r1 = both(conv);
  const auto [b1, e1] = pads(r1.prompt_ids);
  CHECK_EQ(e1 - b1, size_t(4));
  CHECK_EQ(r1.prompt_tokens, uint32_t(r1.prompt_ids.size()));

  // the next turn restores past the unchanged image
  json conv2 = conv;
  conv2.push_back(turn("assistant", on.tok.decode(r1.out_ids)));
  conv2.push_back(turn("user", "and its colour"));
  const Reply r2 = both(conv2);
  CHECK(r2.cached >= e1);

  // another image in its place: no restore past the image's start, another answer
  json conv3 = json::array({system, turn("user", json::array({text("look at this"), image("dog"), text("what is it")}))});
  const Reply r3 = both(conv3);
  CHECK(r3.cached <= b1);
  CHECK(r3.out_ids != r1.out_ids);

  // two images, one wide
  json conv4 = json::array(
      {system, turn("user", json::array({image("cat"), text("and"), image("wide sunset"), text("which is older")}))});
  const Reply r4 = both(conv4);
  size_t n = 0;
  for (uint32_t id : r4.prompt_ids) n += id == kPad;
  CHECK_EQ(n, size_t(4 + 6));

  // a text request after them answers as a server that never saw an image
  const json conv5 = json::array({system, turn("user", "look at this and what is it")});
  const Reply r5 = both(conv5), f5 = fresh.chat(conv5);
  CHECK(r5.out_ids == f5.out_ids);
  std::printf("%s: image turns alike with the cache on and off (restores %u past the image, %u before another), a "
              "text turn after them as on a fresh server\n",
              what, r2.cached, r3.cached);
}

}  // namespace

int main() {
  {   // 1: the serial server
    Fixture on(size_t(1) << 20), off(0), fresh(0);
    conversation(on, off, fresh, "serial");
    CHECK(on.engine.media_sets > 0);
    CHECK(on.engine.media == nullptr);   // the text request's set_media(null)
  }
  {   // 2: a server of several requests
    MockBatchEngine b_on(2), b_off(2), b_fresh(2);
    Fixture on(size_t(1) << 20, true, &b_on), off(0, true, &b_off), fresh(0, true, &b_fresh);
    for (MockBatchEngine* b : {&b_on, &b_off, &b_fresh}) b->words = on.engine.words;
    conversation(on, off, fresh, "scheduler");
  }
  {   // 3, 4
    Fixture f(0), blind(0, /*vision=*/false);
    const json conv = json::array({turn("user", json::array({text("see"), image("wide view")}))});
    const Reply t = f.post("/tokenize", {{"messages", conv}});
    CHECK_EQ(t.status, 200);
    const auto [b, e] = pads(t.prompt_ids);
    CHECK_EQ(e - b, size_t(6));
    CHECK_EQ(t.prompt_ids[b - 1], kStart);
    CHECK_EQ(t.prompt_ids[e], kEnd);

    const Reply no = blind.chat(conv);
    CHECK_EQ(no.status, 400);
    CHECK(no.error.find("image parts are refused") != std::string::npos);
    const Reply bad = f.chat(json::array({turn("user", json::array({image("cat"), image("bad one")}))}));
    CHECK_EQ(bad.status, 400);
    CHECK(bad.error.find("image 2 of 2: cannot decode 'bad one'") != std::string::npos);
    std::printf("tokenize expands an image's pad; refused without a vision side and for an image it refuses: %s\n",
                bad.error.c_str());
  }
  return 0;
}
