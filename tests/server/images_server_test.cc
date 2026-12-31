// host only: chat requests with images through the server and the flow of media input (mqb/media_tower/engine.h), over HTTP on mock engines that write
// what an image's rows and the positions make them write (tests/server/mock.h media_value) and a
// made-up tower on the Level Zero driver that is not there.
// Pinned:
//
//   1. the one-request server: a conversation with an image answers alike with the prefix cache on and off; the next turn
//      restores past the unchanged image, a turn with another image in its place restores no further than the
//      image's start and answers otherwise, two images in one turn; a text request after them answers as a server
//      that never saw an image (the engine's media cleared);
//   2. the same on a server of several requests (two places), the cache on and off;
//   3. /tokenize gives the prompt with each image's pad expanded, from the images' headers (nothing decoded, no tower);
//   4. refusals: image parts on a server with no vision side, and an image the vision side refuses (named, 400) at its
//      header, before any image of the request is decoded;
//   5. Inkling 2 Mini's format (its chat template writes `<|content_image|><|unused_200054|><|end_message|>` an image
//      part, one pad the server expands, positions the token index): 1 and 2 again over a template that writes it,
//      the engine's media holding rows and no positions, /tokenize's expansion, an image part whose text holds the
//      image token itself refused;
//   6. a request whose images' tokens (from their headers) take it past the context is refused (400) with none of them
//      decoded: the one-request server, the scheduler and /tokenize;
//   7. the Qwen family's format (a chat template that writes the pad): an image part whose text holds the image token
//      itself refused (400), as on Inkling's; an image in a message whose role the template writes no images for
//      refused (400) saying so;
//   8. a refusal whose text is not valid UTF-8 is a 400 with a JSON body, and the one-request server serves the next
//      request (its turn was given back);
//   9. a server of several requests: an image request on a slot (its images let go at its end: set_media(null)), then
//      POST /v1/control/reset or reconfigure, then a text request on that slot - the answer a fresh server's;
//  10. two one-token images whose digests differ only in the last byte: neither restores the other's KV, from RAM or
//      from the disk tier after a restart, while each restores past itself;
//  11. --limit-mm-per-prompt: a request of more images is refused (400) before any header is read;
//  12. a server of several requests (queue depth 0, two slots): one image request's tower run holds the tower while a
//      second one's image is decoded; with both reading their images a third image request is refused (503) before
//      its image is decoded, while a text request is served (the image requests hold no place in the queue); both
//      then answer;
//  13. a client that hangs up while its first image is in the tower: its second image is not decoded, and the serial
//      server serves the next request;
//  14. the image's own fault (refused by its decode) is a 400, a decode that cannot allocate a 503 (the host's state)
//      and a tower failure a 503 naming the image, on the one-request server and the scheduler, each serving the next
//      request;
//  15. the decodes wait for room first come, first served: while a big image's decode holds 2 GB of the 2.4 GB, a
//      second big one waits, and a small one that came after it waits behind it although it would fit;
//  16. a server of several requests: an image request in its tower run does not hold POST /v1/control/reset (it is
//      neither a run nor incoming until its images are encoded), and is then served on the reset scheduler;
//  17. a request's images past 400 MP together are refused (400) from their headers, none decoded; once its images
//      have taken longer to decode than the server's limit, the next is refused (400) without being decoded;
//  18. the one-request server: an image request in its tower run has not taken the turn - a text request is served
//      meanwhile, a streamed image request refused by its header gets its 400 in the stream - and is then served;
//  19. the features alive: past the limit a fresh image drops the kept features first; with a request still holding
//      them it is a 503, and once that request has ended the same image is served;
//  20. --log-requests keeps an image part's URL as its sha256 and its size, not the image;
//  21. a request body past httplib's 100 MB (images as base64) is read: refused here by its image's header, not 413;
//  22. --metrics' trace: a request's `images` span, its images counted and their decode and tower times;
//  23. Muse Glimmer 1.5's format (its renderer writes one `<|patch|>` an image part, which the server expands to
//      `<|image_start|>`, the image's tokens and `<|image_end|>`; positions the token index): 1 and 2 again, the
//      second on 8 slots; /tokenize's expansion of two images; images in the system's, an earlier user's, a tool's
//      and the last user's message beside tool definitions, each image's rows at its own place in the prompt's
//      order; `<|patch|>` typed into a text part stays text; an image refused at its header or by its decode is a
//      400 naming it and the next request is served; 8 image requests at once answer as each does alone;
//  24. on servers of one and of three requests, the cache on and off: an image request, one held to a JSON schema and
//      one whose client hangs up arrive together; the first two answer as each does alone, the third stops, and
//      POST /v1/control/reconfigure switches once they have ended;
//  25. Mistral 5's format (one `[IMG]` an image part, which the server expands to the image's tokens, an `[IMG_BREAK]`
//      between two lines of its grid and an `[IMG_END]` behind the last): /tokenize gives every one of them, a prompt
//      read has the same ids, and images that fit the context by their tokens alone and not with the ids between
//      their lines are refused (400) as in 6, the whole prompt counted.
//
// usage: images_server_test
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <unistd.h>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "base64.h"
#include "check.h"
#include "model/inkling2/chat.h"
#include "model/mistral5/chat.h"
#include "model/muse15/chat.h"
#include "model/qwen4/chat.h"
#include "mqb/chat/dialects/qwen_xml.h"
#include "l0/context.h"
#include "l0/ze_null.h"
#include "mqb/chat/grammar.h"
#include "mqb/media_tower/engine.h"
#include "server/comes.h"
#include "server/engine_slots.h"
#include "server/mock.h"
#include "mqb/mnemosyne/prefix_cache.h"
#include "server/server.h"
#include "server/sha256.h"

namespace {

using json = nlohmann::json;

constexpr uint32_t kPad = 248056, kStart = 248053, kEnd = 248054;
// <|unused_200054|>, <|content_image|>, <|end_message|>
constexpr uint32_t kInkPad = 200054, kInkImage = 200005, kInkEnd = 200010;
// <|patch|>, <|image_start|>, <|image_end|>
constexpr uint32_t kMusePad = 200092, kMuseStart = 200080, kMuseEnd = 200081;
// [IMG], [IMG_BREAK], [IMG_END]
constexpr uint32_t kMistralPad = 10, kMistralBreak = 12, kMistralEnd = 13;

struct MallocAlloc : mqb::mnemosyne::HostAlloc {
  void* alloc(size_t n) override { return std::malloc(n); }
  void free(void* p, size_t) override { std::free(p); }
};

// the Qwen4 format's pieces on the mock tokenizer: an image's markers and pad as their ids
struct PiecesTok : MockTok {
  // The words and pieces known when a grammar first asks; every other id is a byte that no grammar here allows.
  std::shared_ptr<const mqb::chat::grammar::TokenTable> token_table() override {
    std::lock_guard<std::recursive_mutex> lock(mu);
    std::vector<std::string> bytes(vocab_used(), "\xff");
    std::vector<uint8_t> marker(vocab_used(), 0);
    const auto set = [&](uint32_t id, const std::string& text) {
      bytes[id] = text;
      marker[id] = text.starts_with("<|");
    };
    for (uint32_t i = 0; i < vocab.size(); ++i) set(1000 + i, piece(1000 + i));
    for (const auto& [id, text] : raw_pieces) set(id, text);
    set(248046, "<|im_end|>");
    return mqb::chat::grammar::TokenTable::make(std::move(bytes), std::move(marker));
  }
  // Muse's renderer writes an image part's `<|patch|>` with no space around it: its own id, as the model's tokenizer
  // reads the special token
  std::vector<uint32_t> encode(std::string_view text) override {
    constexpr std::string_view patch = "<|patch|>";
    std::vector<uint32_t> out;
    for (size_t at = text.find(patch); at != std::string_view::npos; at = text.find(patch)) {
      const std::vector<uint32_t> ids = MockTok::encode(text.substr(0, at));
      out.insert(out.end(), ids.begin(), ids.end());
      out.push_back(kMusePad);
      text.remove_prefix(at + patch.size());
    }
    const std::vector<uint32_t> ids = MockTok::encode(text);
    out.insert(out.end(), ids.begin(), ids.end());
    return out;
  }
  std::vector<uint32_t> encode_pieces(const std::vector<mqb::chat::PromptPiece>& pieces, bool) override {
    std::vector<uint32_t> out;
    for (const mqb::chat::PromptPiece& p : pieces) {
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

// A picture's file is its name: 4 tokens, 6 for names starting "wide", 256 for "huge", as many for "tall" in 128
// lines of two (any other is one line), one for names "dot<c>" (the digest sha256("dot") with its last byte c);
// otherwise the digest from the name, and every value of its rows from the whole digest. A name starting "bad" is
// refused by its header, quoted as it is; one starting "late bad" is refused by its decode, "oom" by a decode that
// cannot allocate, and "fault" fails in the tower. A name holding "big" is a 100 MP picture that holds 2 GB while it
// is decoded, any other one of 1,024 bytes and pixels a token; the decode of a name starting "sleep" takes 250 ms.
// Each step is counted; while `hold` is set a tower run of a name starting "hold" waits (`holding` counts the runs
// waiting), and so does the decode of a name starting "slow" (`slowed`).
class FakeVision final : public mqb::media_tower::Units {
 public:
  explicit FakeVision(const mqb::media_tower::Layout& layout) {
    info_ = {.name = "made-up tower", .width = kMockHidden, .layout = layout, .bounds = {.most = 100'000'000},
             .most_rows = 256, .usual_rows = usual_rows, .request_most = 400'000'000, .identity = "made up"};
  }
  static inline uint32_t usual_rows = 64;   // a test's own, before its server is made
  static inline mqb::media_tower::Budget budget{};
  // the rows the tower gives the image of a name
  static std::vector<uint16_t> features_of(const std::string& name) { return features(digest(name), tokens(name)); }
  mutable std::atomic<int> headers{0}, decodes{0}, runs{0};
  mutable std::mutex mu;
  mutable std::condition_variable cv;
  bool hold = false;           // mu
  mutable int holding = 0;     // mu
  mutable int slowed = 0;      // mu
  // `done`, under mu, once it holds (false after kHang)
  bool until(const std::function<bool()>& done) {
    std::unique_lock<std::mutex> lock(mu);
    return cv.wait_for(lock, kHang, done);
  }
  void open() {
    {
      const std::lock_guard<std::mutex> lock(mu);
      hold = false;
    }
    cv.notify_all();
  }

  const mqb::media_tower::Info& info() const override { return info_; }
  mqb::media_tower::Probed probe(const mqb::media_tower::File& file) const override {
    {
      const std::lock_guard<std::mutex> lock(mu);
      ++headers;
    }
    cv.notify_all();
    const std::string name = name_of(file);
    if (name.starts_with("bad")) throw std::invalid_argument("cannot decode '" + name + "'");
    const bool big = name.find("big") != std::string::npos;
    const uint32_t n = tokens(name);
    return {.grid = grid(name), .host_bytes = big ? 2'000'000'000ull : n * 1024ull,
            .size = big ? 100'000'000ull : n * 1024ull};
  }
  mqb::media_tower::Input prepare(const mqb::media_tower::File& file) const override {
    const std::string name = name_of(file);
    {
      std::unique_lock<std::mutex> lock(mu);
      ++decodes;
      if (name.starts_with("slow")) {
        ++slowed;
        cv.notify_all();
        cv.wait(lock, [&] { return !hold; });
        --slowed;
      }
    }
    cv.notify_all();
    if (name.starts_with("sleep")) std::this_thread::sleep_for(std::chrono::milliseconds(250));
    if (name.starts_with("late bad")) throw std::invalid_argument("cannot decode '" + name + "'");
    if (name.starts_with("oom")) throw std::bad_alloc();
    // the run reads the name back
    return {.grid = {.w = 1}, .out = grid(name), .dim = uint32_t(name.size()),
            .values = std::vector<uint16_t>(name.begin(), name.end()), .digest = digest(name)};
  }
  mqb::media_tower::Tower::Memory memory() const override { return {}; }
  std::unique_ptr<mqb::media_tower::Tower> tower(l0::Context&) const override { return std::make_unique<Run>(*this); }

 private:
  struct Run final : mqb::media_tower::Tower {
    explicit Run(const FakeVision& of_) : of(of_) {}
    const FakeVision& of;
    Memory memory() const override { return {}; }
    void record(std::span<const mqb::media_tower::Input* const> inputs, std::span<uint16_t* const> out, l0::CmdList&,
                std::vector<Stage>*) override {
      const std::string name(inputs[0]->values.begin(), inputs[0]->values.end());
      ++of.runs;
      if (name.starts_with("hold")) {
        std::unique_lock<std::mutex> lock(of.mu);
        ++of.holding;
        of.cv.notify_all();
        of.cv.wait(lock, [&] { return !of.hold; });
        --of.holding;
      }
      if (name.starts_with("fault")) throw std::runtime_error("the device was lost");
      std::ranges::copy(features_of(name), out[0]);
    }
  };
  static std::string name_of(const mqb::media_tower::File& f) { return {f.bytes.begin(), f.bytes.end()}; }
  static bool dot(const std::string& name) { return name.size() == 4 && name.starts_with("dot"); }
  static mqb::media_tower::Grid grid(const std::string& name) {
    if (name.starts_with("tall")) return {.h = 128, .w = 2};
    return {.w = name.starts_with("huge") ? 256u : name.starts_with("wide") ? 6u : dot(name) ? 1u : 4u};
  }
  static uint32_t tokens(const std::string& name) { return grid(name).rows(); }
  static mqb::media_tower::Digest digest(const std::string& name) {
    mqb::media_tower::Digest d = dot(name) ? server::sha256("dot", 3) : server::sha256(name.data(), name.size());
    if (dot(name)) d[31] = uint8_t(name[3]);
    return d;
  }
  static std::vector<uint16_t> features(const mqb::media_tower::Digest& digest, uint32_t tokens) {
    uint16_t seed = 0;
    for (const uint8_t b : digest) seed = uint16_t(seed * 31 + b);
    std::vector<uint16_t> f(size_t(tokens) * kMockHidden);
    for (size_t i = 0; i < f.size(); ++i) f[i] = uint16_t(seed + digest[i % 32] * 131 + i);
    return f;
  }
  mqb::media_tower::Info info_;
};
l0::Context& card() {
  static l0::Context one(0);
  return one;
}

// Inkling's chat template as the server meets it (render_with_kwargs): every content part its own message under the
// role's token, an image part `<|content_image|><|unused_200054|><|end_message|>`; and the Qwen family's (render): the
// parts in order after the role, an image part `<|vision_start|><|image_pad|><|vision_end|>` (spaced, for the mock
// tokenizer) - none in a system message, as a template that writes images for the user's messages only
struct ChatTemplates : MockTemplate {
  std::string render(const nlohmann::ordered_json& messages, const nlohmann::ordered_json&, bool) override {
    std::string out;
    for (const auto& m : messages) {
      out += m.at("role").get<std::string>() + ":";
      const auto& c = m.at("content");
      if (c.is_string()) out += " " + c.get<std::string>();
      else
        for (const auto& p : c)
          out += p.at("type") != "image_url"  ? " " + p.at("text").get<std::string>()
                 : m.at("role") == "system" ? ""
                                            : " <|vision_start|> <|image_pad|> <|vision_end|>";
      out += "\n";
    }
    return out + "assistant: ";
  }
  std::string render_with_kwargs(const nlohmann::ordered_json& messages, const nlohmann::ordered_json&, bool,
                                 const nlohmann::json&) override {
    std::string out = "<|message_system|> <|content_text|> effort <|end_message|>\n";
    for (const auto& m : messages) {
      const std::string who = m.at("role").get<std::string>();
      const std::string role = "<|message_" + (who == "assistant" ? std::string("model") : who) + "|>";
      const auto& c = m.at("content");
      if (c.is_string()) out += role + " <|content_text|> " + c.get<std::string>() + " <|end_message|>\n";
      else
        for (const auto& p : c)
          out += p.at("type") == "image_url"
                     ? role + " <|content_image|> <|unused_200054|> <|end_message|>\n"
                     : role + " <|content_text|> " + p.at("text").get<std::string>() + " <|end_message|>\n";
    }
    return out;
  }
};

struct Reply {
  int status = 0;
  std::string error;
  uint32_t cached = 0, prompt_tokens = 0;
  std::vector<uint32_t> prompt_ids, out_ids;
};

struct Fixture {
  // cache_bytes 0: the cache off. `places`: the requests it runs at once.
  // `format`: Qwen4's, Inkling's over its template and image token, Muse's or Mistral 5's own renderer and image
  // tokens, or the Qwen family's over its template.
  // `tweak`: what a test sets on the options besides.
  explicit Fixture(size_t cache_bytes, bool vision = true, uint32_t places = 1,
                   const mqb::chat::Format& format = model::qwen4::chat_format(),
                   const std::function<void(::server::Options&)>& tweak = {})
      : Fixture(cache_bytes, vision, made(places), format, tweak) {}
  // ... over models of the test's own.
  Fixture(size_t cache_bytes, bool vision, std::vector<std::unique_ptr<StateMockEngine>> models,
          const mqb::chat::Format& format = model::qwen4::chat_format(), const std::function<void(::server::Options&)>& tweak = {})
      : engines(std::move(models)), slots(each(engines)) {
    const bool inkling = &format == &model::inkling2::chat_format();
    tok.index["<|unused_200054|>"] = kInkPad;
    tok.index["<|content_image|>"] = kInkImage;
    tok.index["<|end_message|>"] = kInkEnd;
    tok.index["[IMG]"] = kMistralPad;
    // the markers a server with the cache on looks up: the mock numbers words as they come, so every server knows them
    for (const char* w : {"system", "<|im_start|>", "<|message_system|>", "<|message_user|>", "<|message_model|>",
                          "<|message_tool|>"})
      tok.id_of(w);
    for (int i = 0; i < 24; ++i)
      for (const uint32_t id = tok.id_of("w" + std::to_string(i)); const auto& e : engines) e->words.push_back(id);
    options.host = "127.0.0.1";
    options.port = 0;
    options.served_model = "mock-model";
    options.eos_ids = {248046};
    options.chat_format = &format;
    options.prefix_cache_bytes = cache_bytes;
    options.prefix_alloc = &alloc;
    options.prefix_split_last = true;
    // the control routes switch only the server's own settings
    options.reconfigure = [](const nlohmann::json&, ::server::Options&) { return ::server::Reconfigured{}; };
    if (vision) {
      using mqb::media_tower::Positions;
      const bool muse = &format == &model::muse::chat_format(), mistral = &format == &model::mistral5::chat_format();
      fake = std::make_unique<FakeVision>(
          muse      ? mqb::media_tower::Layout{.pad = kMusePad, .wrap = {kMuseStart, kMuseEnd}, .positions = Positions::Index}
          : mistral ? mqb::media_tower::Layout{.pad = kMistralPad, .wrap = {0, kMistralEnd}, .line = kMistralBreak}
          : inkling ? mqb::media_tower::Layout{.pad = kInkPad, .positions = Positions::Index}
                    : mqb::media_tower::Layout{.pad = kPad, .positions = Positions::Grid});
      const mqb::media_tower::Engine::Seat seat{.units = fake.get(), .card = &card()};
      options.media = std::make_shared<mqb::media_tower::Engine>(std::span(&seat, 1), FakeVision::budget);
    }
    if (tweak) tweak(options);
    server = std::make_unique<::server::Server>(::server::Deps{tok, tmpl}, options, slots);
    CHECK(server->start());
  }
  ~Fixture() {
    server->stop();
    server.reset();
    options.media.reset();   // its units are the fixture's
  }

  Reply post(const std::string& route, const json& body) {
    httplib::Client client("127.0.0.1", server->bound_port());
    client.set_read_timeout(30);   // a server that stops answering fails the test instead of hanging it
    const auto response = client.Post(route, body.dump(), "application/json");
    CHECK(response);
    Reply r;
    r.status = response->status;
    const json j = json::parse(response->body);
    if (r.status != 200) {
      r.error = j.at("error").at("message").get<std::string>();
    } else if (route.starts_with("/v1/control/")) {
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
  Reply tokenize(const json& messages) {   // rendered as chat() renders them
    return post("/tokenize", {{"messages", messages}, {"chat_template_kwargs", {{"enable_thinking", false}}}});
  }
  Reply chat(const json& messages, uint32_t max_tokens = 8) {
    return post("/v1/chat/completions", {{"model", "mock-model"}, {"messages", messages}, {"max_tokens", max_tokens},
                                         {"return_token_ids", true},
                                         {"chat_template_kwargs", {{"enable_thinking", false}}}});
  }

  static std::vector<std::unique_ptr<StateMockEngine>> made(uint32_t n) {
    std::vector<std::unique_ptr<StateMockEngine>> out;
    while (out.size() < n) out.push_back(std::make_unique<StateMockEngine>());
    return out;
  }
  static std::vector<MockModel*> each(const std::vector<std::unique_ptr<StateMockEngine>>& of) {
    std::vector<MockModel*> out;
    for (const auto& e : of) out.push_back(e.get());
    return out;
  }

  PiecesTok tok;
  ChatTemplates tmpl;
  std::vector<std::unique_ptr<StateMockEngine>> engines;   // one a place
  StateMockEngine& engine = *engines[0];
  EngineSlots slots;
  MallocAlloc alloc;
  ::server::Options options;
  std::unique_ptr<FakeVision> fake;
  std::unique_ptr<::server::Server> server;
};

std::string url_of(const std::string& name) {
  return "data:image/png;base64," + base64(std::vector<uint8_t>(name.begin(), name.end()));
}
json image(const std::string& name) { return {{"type", "image_url"}, {"image_url", {{"url", url_of(name)}}}}; }
json text(const std::string& t) { return {{"type", "text"}, {"text", t}}; }
json turn(const std::string& role, const json& content) { return {{"role", role}, {"content", content}}; }

// the index of the first pad and one past the last
std::array<size_t, 2> pads(const std::vector<uint32_t>& ids, uint32_t pad = kPad) {
  size_t first = ids.size(), last = 0;
  for (size_t i = 0; i < ids.size(); ++i)
    if (ids[i] == pad) {
      first = std::min(first, i);
      last = i + 1;
    }
  return {first, last};
}

// The lengths of the prompt's runs of Muse image tokens, each between <|image_start|> and <|image_end|>.
std::vector<size_t> muse_runs(const std::vector<uint32_t>& ids) {
  std::vector<size_t> runs;
  for (size_t i = 0; i < ids.size();) {
    if (ids[i] != kMusePad) {
      CHECK(ids[i] != kMuseEnd);
      CHECK(ids[i] != kMuseStart || (i + 1 < ids.size() && ids[i + 1] == kMusePad));
      ++i;
      continue;
    }
    size_t e = i;
    while (e < ids.size() && ids[e] == kMusePad) ++e;
    CHECK(i > 0 && ids[i - 1] == kMuseStart && e < ids.size() && ids[e] == kMuseEnd);
    runs.push_back(e - i);
    i = e + 1;
  }
  return runs;
}

// The same conversation on servers with the cache on and off (and a fresh server for the text request after the
// images); each pair must answer alike.
void conversation(Fixture& on, Fixture& off, Fixture& fresh, const char* what, uint32_t pad = kPad) {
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
  const auto [b1, e1] = pads(r1.prompt_ids, pad);
  CHECK_EQ(e1 - b1, size_t(4));
  if (pad != kPad && on.engine.seen) {   // serial: Inkling's and Muse's media is rows at the pads, no positions
    CHECK(on.engine.media == nullptr);       // let go at the request's end
    const mqb::media_tower::Placed& m = *on.engine.seen;
    CHECK(m.pos.empty() && m.shift == 0 && m.files.size() == 1 && m.files[0].at == b1);
    CHECK_EQ(m.files[0].rows.bf16->size(), size_t(4) * kMockHidden);
  }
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
  for (uint32_t id : r4.prompt_ids) n += id == pad;
  CHECK_EQ(n, size_t(4 + 6));

  // a text request after them answers as a server that never saw an image
  const json conv5 = json::array({system, turn("user", "look at this and what is it")});
  const Reply r5 = both(conv5), f5 = fresh.chat(conv5);
  CHECK(r5.out_ids == f5.out_ids);
  std::printf("%s: image turns alike with the cache on and off (restores %u past the image, %u before another), a "
              "text turn after them as on a fresh server\n",
              what, r2.cached, r3.cached);
}

// StateMockEngine whose rows offer its words in turn from the state's own on, so that a request held to a grammar writes
// the first one it allows, and the end of the text where it allows none.
struct Choosing : StateMockEngine {
  std::atomic<uint32_t> steps{0};
  void offer(uint32_t, uint32_t id, std::span<float> logits) override {
    const size_t from = size_t(std::ranges::find(words, id) - words.begin());
    logits[248046] = 1.f;
    for (size_t i = words.size(); i-- > 0;) logits[words[(from + i) % words.size()]] = 80.f - float(i);
  }
  void step_begins() override {
    StateMockEngine::step_begins();
    ++steps;
  }
};

// 24: `n` requests at once.
void beside(uint32_t n, size_t cache_bytes) {
  std::vector<std::unique_ptr<StateMockEngine>> models;
  std::vector<Choosing*> e;
  while (models.size() < n) {
    auto one = std::make_unique<Choosing>();
    e.push_back(one.get());
    models.push_back(std::move(one));
  }
  Fixture f(cache_bytes, true, std::move(models));
  for (const uint32_t id : f.tok.raw("{}[]\":,colrsedgnbu", 1))
    for (Choosing* c : e) c->words.push_back(id);
  const auto steps = [&] {
    uint32_t all = 0;
    for (const Choosing* c : e) all += c->steps;
    return all;
  };
  const json picture = json::array({turn("user", json::array({text("what is this"), image("wide cat")}))});
  const json schema = json::parse(R"({"type": "object", "properties": {"colors": {"type": "array", "minItems": 6,
      "maxItems": 6, "items": {"enum": ["red", "green", "blue"]}}}, "required": ["colors"], "additionalProperties": false})");
  const auto constrained = [&] {
    return f.post("/v1/chat/completions",
                  {{"model", "mock-model"}, {"messages", json::array({turn("user", "name six colors")})},
                   {"max_tokens", 200}, {"return_token_ids", true}, {"chat_template_kwargs", {{"enable_thinking", false}}},
                   {"response_format", {{"type", "json_schema"}, {"json_schema", {{"name", "c"}, {"schema", schema}}}}}});
  };
  const Reply seen = f.chat(picture, 40), colors = constrained();   // each alone
  CHECK(seen.status == 200 && colors.status == 200);
  CHECK_EQ(seen.out_ids.size(), size_t(40));
  const json answer = json::parse(f.tok.decode(colors.out_ids));
  CHECK_EQ(answer.at("colors").size(), size_t(6));

  for (Choosing* c : e) c->step_us = 2000;
  const uint32_t before = steps();
  const auto status = [&] {
    const auto r = httplib::Client("127.0.0.1", f.server->bound_port()).Get("/v1/status");
    CHECK(r);
    const json j = json::parse(r->body);
    return std::pair(j.at("running").get<uint32_t>(), j.at("waiting").get<uint32_t>());
  };
  const auto until = [&](uint32_t running, uint32_t waiting) {
    CHECK(comes([&] { return status() == std::pair(running, waiting); }));
  };
  std::thread gone([&] {   // its client leaves after half a second
    httplib::Client c("127.0.0.1", f.server->bound_port());
    c.set_read_timeout(0, 500'000);
    CHECK(!c.Post("/v1/chat/completions",
                  json{{"messages", json::array({turn("user", "write forever")})}, {"max_tokens", 900}}.dump(),
                  "application/json"));
  });
  until(1, 0);
  Reply a, b;
  std::thread ta([&] { a = f.chat(picture, 40); }), tb([&] { b = constrained(); });
  until(n, 3 - n);
  // the settings switch once these three have ended
  CHECK_EQ(f.post("/v1/control/reconfigure", {{"prefill-chunk", 64}}).status, 200);
  gone.join();
  ta.join();
  tb.join();
  CHECK(a.status == 200 && b.status == 200);
  CHECK(a.out_ids == seen.out_ids);
  CHECK(b.out_ids == colors.out_ids);
  CHECK_EQ(f.slots.copy().most_rows, size_t(n));
  CHECK(steps() - before < 900);   // the request whose client left stopped
  CHECK(f.chat(picture, 40).out_ids == seen.out_ids);
  CHECK(constrained().out_ids == colors.out_ids);
  std::printf("%u at once, cache %s: an image, an answer held to a schema (%s) and a client that leaves; both answers as "
              "alone, and after a switch of the settings\n", n, cache_bytes ? "on" : "off", answer.dump().c_str());
}

}  // namespace

int main() {
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens: a machine's card lock is not asked for
  ze_null::cards(1);
  for (const uint32_t n : {1u, 3u})
    for (const size_t cache : {size_t(0), size_t(1) << 20}) beside(n, cache);
  {   // 1: the one-request server
    Fixture on(size_t(1) << 20), off(0), fresh(0);
    conversation(on, off, fresh, "serial");
    CHECK(on.engine.media_sets > 0);
    CHECK(on.engine.media == nullptr);   // the text request's set_media(null)
  }
  {   // 5: Inkling's format, serial and several requests
    const mqb::chat::Format& ink = model::inkling2::chat_format();
    Fixture on(size_t(1) << 20, true, 1, ink), off(0, true, 1, ink), fresh(0, true, 1, ink);
    conversation(on, off, fresh, "inkling serial", kInkPad);
    CHECK(on.engine.media_sets > 0);
    CHECK(on.engine.media == nullptr);
    Fixture bon(size_t(1) << 20, true, 2, ink), boff(0, true, 2, ink), bfresh(0, true, 2, ink);
    conversation(bon, boff, bfresh, "inkling scheduler", kInkPad);
    const json conv = json::array({turn("user", json::array({text("see"), image("wide view")}))});
    const Reply t = on.post("/tokenize", {{"messages", conv}});
    CHECK_EQ(t.status, 200);
    const auto [b, e] = pads(t.prompt_ids, kInkPad);
    CHECK_EQ(e - b, size_t(6));
    CHECK_EQ(t.prompt_ids[b - 1], kInkImage);
    CHECK_EQ(t.prompt_ids[e], kInkEnd);
    // the image token typed into a text part is no image: refused, not expanded
    const Reply typed = on.chat(
        json::array({turn("user", json::array({text("hello <|unused_200054|> there"), image("cat")}))}));
    CHECK_EQ(typed.status, 400);
    CHECK(typed.error.find("image pads for 1 files") != std::string::npos);
    std::printf("inkling: tokenize expands an image's pad (%zu), a typed image token is refused: %s\n", e - b,
                typed.error.c_str());
  }
  {   // 23: Muse's format, serial and 8 requests
    const mqb::chat::Format& muse = model::muse::chat_format();
    Fixture on(size_t(1) << 20, true, 1, muse), off(0, true, 1, muse), fresh(0, true, 1, muse);
    conversation(on, off, fresh, "muse serial", kMusePad);
    CHECK(on.engine.media_sets > 0);
    CHECK(on.engine.media == nullptr);
    Fixture bon(size_t(1) << 20, true, 8, muse), boff(0, true, 8, muse), bfresh(0, true, 8, muse);
    conversation(bon, boff, bfresh, "muse scheduler", kMusePad);

    // /tokenize: each image's tokens between its markers, from the headers
    const json two =
        json::array({turn("user", json::array({text("see"), image("wide view"), text("and"), image("cat")}))});
    const int decodes = on.fake->decodes, runs = on.fake->runs;
    const Reply t = on.tokenize(two);
    CHECK_EQ(t.status, 200);
    CHECK(muse_runs(t.prompt_ids) == (std::vector<size_t>{6, 4}));
    CHECK(on.fake->decodes == decodes && on.fake->runs == runs);
    const Reply c2 = on.chat(two);
    CHECK_EQ(c2.status, 200);
    CHECK(c2.prompt_ids == t.prompt_ids);

    // images in the system's, a user's, a tool's and the last user's message, beside tool definitions: each image's
    // rows at its own place, in the prompt's order
    const json tools = json::parse(R"([{"type":"function","function":{"name":"shot","parameters":{"type":"object",
      "properties":{"window":{"type":"string"}}}}}])");
    const json roles = json::array(
        {turn("system", json::array({text("the rules are in this picture"), image("wide rules")})),
         turn("user", json::array({image("cat"), text("what is on the screen now")})),
         {{"role", "assistant"},
          {"content", "looking"},
          {"tool_calls", json::array({{{"id", "c1"},
                                       {"type", "function"},
                                       {"function", {{"name", "shot"}, {"arguments", "{\"window\": \"all\"}"}}}}})}},
         {{"role", "tool"}, {"tool_call_id", "c1"}, {"content", json::array({text("the screen"), image("wide screen")})}},
         turn("user", json::array({text("and this one"), image("dot1")}))});
    const Reply r = on.post("/v1/chat/completions",
                            {{"model", "mock-model"}, {"messages", roles}, {"tools", tools}, {"max_tokens", 8},
                             {"return_token_ids", true}, {"chat_template_kwargs", {{"enable_thinking", false}}}});
    if (r.status != 200) std::fprintf(stderr, "muse roles: %s\n", r.error.c_str());
    CHECK_EQ(r.status, 200);
    CHECK(muse_runs(r.prompt_ids) == (std::vector<size_t>{6, 4, 6, 1}));
    const mqb::media_tower::Placed& m = *on.engine.seen;
    CHECK(m.pos.empty() && m.shift == 0 && m.files.size() == 4);
    const char* names[4] = {"wide rules", "cat", "wide screen", "dot1"};
    for (size_t k = 0; k < 4; ++k) {
      const std::vector<uint16_t> want = FakeVision::features_of(names[k]);
      CHECK(*m.files[k].rows.bf16 == want);
      CHECK(r.prompt_ids[m.files[k].at] == kMusePad && r.prompt_ids[m.files[k].at - 1] == kMuseStart);
      CHECK(r.prompt_ids[m.files[k].at + want.size() / kMockHidden] == kMuseEnd);
    }

    // the image token typed into a text part is text: the renderer breaks it, one image's tokens in the prompt
    const Reply typed =
        on.chat(json::array({turn("user", json::array({text("hello <|patch|> there"), image("cat")}))}));
    CHECK_EQ(typed.status, 200);
    CHECK(muse_runs(typed.prompt_ids) == (std::vector<size_t>{4}));

    // an image refused at its header, or by its decode: a 400 naming it, and the next request is served
    for (Fixture* f : {&on, &bon}) {
      const int before = f->fake->decodes;
      const Reply bad = f->chat(json::array({turn("user", json::array({image("new cat"), image("bad one")}))}));
      CHECK_EQ(bad.status, 400);
      CHECK(bad.error.find("image 2 of 2: cannot decode 'bad one'") != std::string::npos);
      CHECK_EQ(f->fake->decodes.load(), before);   // refused at its header: the image before it was not decoded
      const Reply late = f->chat(json::array({turn("user", json::array({image("late bad one")}))}));
      CHECK_EQ(late.status, 400);
      CHECK(late.error.find("image 1 of 1: cannot decode 'late bad one'") != std::string::npos);
      CHECK_EQ(f->chat(json::array({turn("user", "look at this and what is it")})).status, 200);
    }

    // 8 image requests at once on 8 slots answer as each does alone, on the same server with the cache off
    std::vector<json> convs;
    for (int i = 0; i < 8; ++i)
      convs.push_back(json::array({turn("user", json::array({text("look at picture " + std::to_string(i)),
                                                              image((i % 2 ? "wide pic " : "pic ") + std::to_string(i)),
                                                              text("what is it")}))}));
    std::vector<Reply> alone(8), together(8);
    for (int i = 0; i < 8; ++i) {
      alone[i] = boff.chat(convs[i]);
      CHECK_EQ(alone[i].status, 200);
    }
    std::vector<std::thread> clients;
    for (int i = 0; i < 8; ++i) clients.emplace_back([&, i] { together[i] = boff.chat(convs[i]); });
    for (std::thread& c : clients) c.join();
    for (int i = 0; i < 8; ++i) {
      CHECK_EQ(together[i].status, 200);
      CHECK(together[i].prompt_ids == alone[i].prompt_ids);
      CHECK(together[i].out_ids == alone[i].out_ids);
      CHECK(muse_runs(together[i].prompt_ids) == (std::vector<size_t>{i % 2 ? size_t(6) : size_t(4)}));
    }
    std::printf("muse: tokenize wraps each image's tokens (6 and 4), images of four messages in the prompt's order, a "
                "typed <|patch|> stays text, refused images are 400s, 8 image requests at once answer as alone\n");
  }
  {   // 2: a server of several requests
    Fixture on(size_t(1) << 20, true, 2), off(0, true, 2), fresh(0, true, 2);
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
    CHECK(f.fake->headers == 1 && f.fake->decodes == 0 && f.fake->runs == 0);   // from the header alone

    const Reply no = blind.chat(conv);
    CHECK_EQ(no.status, 400);
    CHECK(no.error.find("image parts are refused") != std::string::npos);
    const int decodes = f.fake->decodes;
    const Reply bad = f.chat(json::array({turn("user", json::array({image("cat"), image("bad one")}))}));
    CHECK_EQ(bad.status, 400);
    CHECK(bad.error.find("image 2 of 2: cannot decode 'bad one'") != std::string::npos);
    CHECK_EQ(f.fake->decodes.load(), decodes);   // refused at its header: the image before it was not decoded either
    std::printf("tokenize expands an image's pad; refused without a vision side and for an image it refuses: %s\n",
                bad.error.c_str());
  }
  {   // 6: more images than the context (1024) holds: six of 256 tokens refused from their headers, none decoded
    Fixture serial(0), batched(0, true, 2);
    json parts = json::array({text("see")});
    for (int i = 0; i < 6; ++i) parts.push_back(image("huge " + std::to_string(i)));
    const json conv = json::array({turn("user", parts)});
    const auto over = [&](Fixture& f, const std::string& route, const char* what) {
      const int headers = f.fake->headers, decodes = f.fake->decodes;
      const Reply r = route == "/tokenize" ? f.post(route, {{"messages", conv}}) : f.chat(conv);
      CHECK_EQ(r.status, 400);
      CHECK(r.error.find(" tokens with its 6 images; max_model_len is 1024") != std::string::npos);
      CHECK_EQ(f.fake->headers - headers, 6);
      CHECK_EQ(f.fake->decodes.load(), decodes);
      std::printf("%s: %s (%d headers read, none decoded)\n", what, r.error.c_str(), f.fake->headers - headers);
    };
    over(serial, "/v1/chat/completions", "serial");
    over(batched, "/v1/chat/completions", "scheduler");
    over(serial, "/tokenize", "tokenize");
  }
  {   // 7: the Qwen family's format: the image pad typed into a text part beside an image part is refused (400)
    Fixture q(0, true, 1, mqb::chat::qwen_xml());
    q.tok.index["<|image_pad|>"] = kPad;
    const Reply typed =
        q.chat(json::array({turn("user", json::array({text("hello <|image_pad|> there"), image("cat")}))}));
    CHECK_EQ(typed.status, 400);
    CHECK(typed.error.find("image pads for 1 files: the image token is written by image parts only") !=
          std::string::npos);
    std::printf("qwen: a typed image token is refused: %s\n", typed.error.c_str());
    const Reply dropped = q.chat(json::array({turn("system", json::array({text("see"), image("cat")})),
                                              turn("user", json::array({image("dog")}))}));
    CHECK_EQ(dropped.status, 400);
    CHECK(dropped.error.starts_with("the chat template wrote 1 of the request's 2 image parts"));
    std::printf("qwen: an image in a role the template writes none for is refused: %s\n", dropped.error.c_str());
  }
  {   // 8: a refusal whose text is not valid UTF-8 answers 400 with a JSON body, and the one-request server serves on
    Fixture f(0);
    const Reply r = f.chat(json::array({turn("user", json::array({image("bad \xc3")}))}));   // half a character
    CHECK_EQ(r.status, 400);
    CHECK(r.error.find("image 1 of 1: cannot decode 'bad ") != std::string::npos);
    const Reply next = f.chat(json::array({turn("user", "look at this and what is it")}));
    CHECK_EQ(next.status, 200);
    std::printf("a refusal that is not valid UTF-8: 400 (%s), the next request served\n", r.error.c_str());
  }
  {   // 9: a slot's images do not outlive POST /v1/control/reset or /v1/control/reconfigure (the engine keeps them
      // across its reset_to_load): the next text request on the slot answers as on a fresh server
    Fixture f(0, true, 2), fresh(0, true, 2);
    const json pic = json::array({turn("user", json::array({text("look at this"), image("cat"), text("what is it")}))});
    const json words = json::array({turn("user", "look at this and what is it")});
    const Reply want = fresh.chat(words);
    CHECK_EQ(want.status, 200);
    CHECK(f.chat(words).out_ids == want.out_ids);   // (the mock tokenizer numbers words as it first sees them)
    for (const auto& [route, body] : {std::pair<std::string, json>{"/v1/control/reset", json::object()},
                                      {"/v1/control/reconfigure", {{"prefill-chunk", 64}}}}) {
      CHECK_EQ(f.chat(pic).status, 200);
      CHECK(f.engines[0]->seen != nullptr || f.engines[1]->seen != nullptr);     // the image request ran on a slot
      CHECK(f.engines[0]->media == nullptr && f.engines[1]->media == nullptr);   // and its images were let go at its end
      CHECK_EQ(f.post(route, body).status, 200);
      const Reply r = f.chat(words);
      CHECK_EQ(r.status, 200);
      CHECK(f.engines[0]->media == nullptr && f.engines[1]->media == nullptr);   // set_media(null) before the text request
      CHECK(r.out_ids == want.out_ids);
      std::printf("%s: the next text request on the image's slot answers as on a fresh server\n", route.c_str());
    }
  }
  {   // 10: one-token images whose digests differ only in the last byte never restore each other's KV: in RAM, and
      // from the disk tier after a restart (each server numbers the words first in the same order: the mock tokenizer
      // numbers words as it first sees them)
    const json system = turn("system", "you look at pictures and say what is in them in a few words please");
    const auto conv = [&](const char* name) {
      return json::array({system, turn("user", json::array({text("look at this"), image(name), text("what is it")}))});
    };
    Fixture off(0);
    CHECK_EQ(off.chat(conv("dot1")).status, 200);
    const Reply want = off.chat(conv("dot2"));
    CHECK_EQ(want.status, 200);
    const size_t at = pads(want.prompt_ids)[0];
    CHECK_EQ(pads(want.prompt_ids)[1] - at, size_t(1));
    const auto apart = [&](const Reply& r, const char* where) {
      CHECK_EQ(r.status, 200);
      CHECK(r.cached <= at);
      CHECK(r.out_ids == want.out_ids);
      std::printf("%s: the other one-token image restores %u ids, its first token at %zu\n", where, r.cached, at);
    };
    {
      Fixture ram(size_t(1) << 20);
      CHECK_EQ(ram.chat(conv("dot1")).status, 200);
      apart(ram.chat(conv("dot2")), "RAM");
      CHECK(ram.chat(conv("dot1")).cached > at);   // the same image restores past itself
    }
    const std::string dir = (std::filesystem::temp_directory_path() /
                             ("images_server_test." + std::to_string(::getpid()))).string();
    std::filesystem::create_directories(dir);
    const auto disk = [&](server::Options& o) {
      o.prefix_disk.dir = dir;
      o.prefix_disk.cap_bytes = size_t(1) << 30;
      o.prefix_disk.model = "mock";
    };
    {
      Fixture first(size_t(1) << 20, true, 1, model::qwen4::chat_format(), disk);
      CHECK_EQ(first.chat(conv("dot1")).status, 200);
    }   // its entries written out as it stops
    {
      Fixture second(size_t(1) << 20, true, 1, model::qwen4::chat_format(), disk);
      CHECK_EQ(second.tokenize(conv("dot1")).status, 200);
      apart(second.chat(conv("dot2")), "disk");
    }
    {
      Fixture third(size_t(1) << 20, true, 1, model::qwen4::chat_format(), disk);
      CHECK_EQ(third.tokenize(conv("dot1")).status, 200);
      CHECK(third.chat(conv("dot1")).cached > at);   // the disk tier restores the same image past itself
    }
    std::filesystem::remove_all(dir);
  }
  {   // 11: --limit-mm-per-prompt
    Fixture f(0, true, 1, model::qwen4::chat_format(), [](server::Options& o) { o.image_limit = 2; });
    const Reply over =
        f.chat(json::array({turn("user", json::array({image("cat"), image("dog"), image("wide sunset")}))}));
    CHECK_EQ(over.status, 400);
    CHECK_EQ(over.error, "3 images in one request; this server takes at most 2 (--limit-mm-per-prompt)");
    CHECK(f.fake->headers == 0 && f.fake->decodes == 0);
    CHECK_EQ(f.chat(json::array({turn("user", json::array({image("cat"), image("dog")}))})).status, 200);
    std::printf("over the image limit: %s (nothing read)\n", over.error.c_str());
  }
  {   // 12: decodes beside a tower run, and the queue's places taken before any decode
    Fixture f(0, true, 2, model::qwen4::chat_format(), [](server::Options& o) { o.queue_depth = 0; });
    FakeVision& v = *f.fake;
    const auto pic = [](const char* name) {
      return json::array({turn("user", json::array({text("see"), image(name)}))});
    };
    v.hold = true;
    Reply first, second;
    std::thread a([&] { first = f.chat(pic("hold one")); });
    CHECK(v.until([&] { return v.holding == 1; }));
    std::thread c([&] { second = f.chat(pic("free two")); });
    // the second image decoded while the first one's tower run holds the tower
    CHECK(v.until([&] { return v.decodes == 2 && v.holding == 1; }));
    const Reply busy = f.chat(pic("third"));
    CHECK_EQ(busy.status, 503);
    CHECK_EQ(v.decodes.load(), 2);   // refused before its image was decoded
    CHECK_EQ(v.headers.load(), 3);
    const Reply words = f.chat(json::array({turn("user", "no image")}));
    CHECK_EQ(words.status, 200);   // the image requests hold no place in the queue
    v.open();
    a.join();
    c.join();
    CHECK(first.status == 200 && second.status == 200);
    CHECK_EQ(f.chat(pic("third")).status, 200);   // the places were given back
    std::printf("an image decoded beside another's tower run; the third refused before decoding it (%s), a text request "
                "served\n", busy.error.c_str());
  }
  {   // 13: a client that hangs up in its first image's tower run: the second image is not decoded
    Fixture f(0);
    FakeVision& v = *f.fake;
    v.hold = true;
    std::thread client([&] {   // gives up after 1 s and closes its connection
      const json two = json::array({turn("user", json::array({image("hold on"), image("next")}))});
      httplib::Client c("127.0.0.1", f.server->bound_port());
      c.set_read_timeout(1);
      CHECK(!c.Post("/v1/chat/completions", json{{"model", "mock-model"}, {"messages", two}}.dump(),
                    "application/json"));
    });
    CHECK(v.until([&] { return v.holding == 1; }));
    client.join();
    v.open();
    const Reply next = f.chat(json::array({turn("user", "look at this and what is it")}));
    CHECK_EQ(next.status, 200);
    CHECK(v.headers == 2 && v.decodes == 1 && v.runs == 1);
    std::printf("a client gone in its first image: the second was not decoded, the next request served\n");
  }
  {   // 14: the image's fault is a 400, no host memory a 503, the tower's fault a 503; the server serves on
    Fixture serial(0), batched(0, true, 2);
    for (Fixture* f : {&serial, &batched}) {
      const auto one = [&](const char* name) {
        return f->chat(json::array({turn("user", json::array({image(name)}))}));
      };
      const Reply late = one("late bad"), oom = one("oom"), fault = one("fault");
      CHECK_EQ(late.status, 400);
      CHECK_EQ(late.error, "image 1 of 1: cannot decode 'late bad'");
      CHECK_EQ(oom.status, 503);
      CHECK_EQ(oom.error, "image 1 of 1: the host memory it needs cannot be allocated now: retry later");
      CHECK_EQ(fault.status, 503);
      CHECK_EQ(fault.error, "image 1 of 1: the made-up tower failed: the device was lost");
      CHECK_EQ(one("cat").status, 200);
      std::printf("%s: refused by its decode %d, out of memory %d, a tower fault %d (%s)\n",
                  f == &serial ? "serial" : "scheduler", late.status, oom.status, fault.status, fault.error.c_str());
    }
  }
  {   // 15: first come, first served among the decodes waiting for room
    Fixture f(0, true, 4, model::qwen4::chat_format(), [](server::Options& o) { o.queue_depth = 4; });
    FakeVision& v = *f.fake;
    const auto pic = [](const char* name) {
      return json::array({turn("user", json::array({text("see"), image(name)}))});
    };
    v.hold = true;
    Reply ra, rb, rc;
    std::thread a([&] { ra = f.chat(pic("slow big one")); });
    CHECK(v.until([&] { return v.slowed == 1; }));
    std::thread bt([&] { rb = f.chat(pic("big two")); });
    CHECK(v.until([&] { return v.headers == 2; }));
    std::this_thread::sleep_for(std::chrono::milliseconds(300));   // the second one waits for room
    std::thread c([&] { rc = f.chat(pic("small three")); });
    CHECK(v.until([&] { return v.headers == 3; }));
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    CHECK_EQ(v.decodes.load(), 1);   // the small one waits behind the second big one
    v.open();
    a.join();
    bt.join();
    c.join();
    CHECK(ra.status == 200 && rb.status == 200 && rc.status == 200);
    CHECK_EQ(v.decodes.load(), 3);
    std::printf("decodes wait first come, first served: a small image behind a big one waiting for room waits too\n");
  }
  {   // 16: an image request in its tower run does not hold a reset of the scheduler
    Fixture f(0, true, 2);
    FakeVision& v = *f.fake;
    v.hold = true;
    Reply first;
    std::thread a([&] { first = f.chat(json::array({turn("user", json::array({text("see"), image("hold on")}))})); });
    CHECK(v.until([&] { return v.holding == 1; }));
    std::atomic<bool> reset{false};
    std::thread r([&] {
      CHECK_EQ(f.post("/v1/control/reset", json::object()).status, 200);
      reset = true;
    });
    CHECK(comes([&] { return reset.load(); }));   // answered while the image is still in the tower
    CHECK(v.until([&] { return v.holding == 1; }));
    v.open();
    a.join();
    r.join();
    CHECK_EQ(first.status, 200);
    std::printf("a reset answered while an image request was in its tower run; the request then served\n");
  }
  {   // 17: a request's pixels and decode time
    Fixture f(0, true, 1, model::qwen4::chat_format(), [](server::Options& o) { o.image_decode_s = 0.2; });
    FakeVision& v = *f.fake;
    json parts = json::array({text("see")});
    for (const char* name : {"big a", "big b", "big c", "big d", "big e"}) parts.push_back(image(name));
    const Reply many = f.chat(json::array({turn("user", parts)}));
    CHECK_EQ(many.status, 400);
    CHECK(many.error.find("500 MP") != std::string::npos);
    CHECK_EQ(v.decodes.load(), 0);
    const Reply slow = f.chat(json::array({turn("user", json::array({image("sleep one"), image("sleep two")}))}));
    CHECK_EQ(slow.status, 400);
    CHECK(slow.error.starts_with("image 2 of 2:") && slow.error.find("to decode") != std::string::npos);
    CHECK_EQ(v.decodes.load(), 1);
    CHECK_EQ(f.chat(json::array({turn("user", json::array({image("sleep three")}))})).status, 200);
    std::printf("past 400 MP refused from the headers (%s); past the decode time the next image refused (%s)\n",
                many.error.c_str(), slow.error.c_str());
  }
  {   // 18: the one-request server reads a request's images before its turn
    Fixture f(0);
    FakeVision& v = *f.fake;
    v.hold = true;
    Reply first;
    std::thread a([&] { first = f.chat(json::array({turn("user", json::array({text("see"), image("hold on")}))})); });
    CHECK(v.until([&] { return v.holding == 1; }));
    CHECK_EQ(f.chat(json::array({turn("user", "no image")})).status, 200);
    httplib::Client c("127.0.0.1", f.server->bound_port());
    const auto streamed = c.Post("/v1/chat/completions",
                                 json{{"model", "mock-model"}, {"stream", true},
                                      {"messages", json::array({turn("user", json::array({image("bad one")}))})}}
                                     .dump(),
                                 "application/json");
    CHECK(streamed && streamed->status == 200);
    CHECK(streamed->body.find("cannot decode 'bad one'") != std::string::npos);
    CHECK(streamed->body.find("[DONE]") != std::string::npos);
    CHECK(v.until([&] { return v.holding == 1; }));
    v.open();
    a.join();
    CHECK_EQ(first.status, 200);
    std::printf("serial: a text request served while an image request was in its tower run\n");
  }
  {   // 19: the features alive (64 bytes an image of 4 tokens), 160 bytes of them at most
    FakeVision::usual_rows = 5;
    FakeVision::budget.live_files = 2;
    Fixture f(0);
    FakeVision::usual_rows = 64;
    FakeVision::budget = {};
    const auto pics = [](std::initializer_list<const char*> names) {
      json parts = json::array({text("see")});
      for (const char* name : names) parts.push_back(image(name));
      return json::array({turn("user", parts)});
    };
    CHECK_EQ(f.chat(pics({"one", "two"})).status, 200);   // kept: 128 bytes
    f.engine.seen.reset();   // (the mock's own hold on the last request's images)
    CHECK_EQ(f.chat(pics({"three", "four"})).status, 200);   // one and two dropped from the kept ones
    f.engine.seen.reset();
    const Reply three = f.chat(pics({"five", "six", "seven"}));   // 192 bytes held by the one request
    CHECK_EQ(three.status, 503);
    CHECK(three.error.starts_with("image 3 of 3: the host memory"));
    CHECK_EQ(f.chat(pics({"seven"})).status, 200);
    std::printf("features past the limit drop the kept ones, then refuse (%s)\n", three.error.c_str());
  }
  {   // 20: the request log
    const std::string dir = (std::filesystem::temp_directory_path() / ("images_log_" + std::to_string(getpid())))
                                .string();
    std::filesystem::create_directories(dir);
    Fixture f(0, true, 1, model::qwen4::chat_format(), [&](server::Options& o) { o.log_requests_dir = dir; });
    CHECK_EQ(f.chat(json::array({turn("user", json::array({text("see"), image("a secret picture")}))})).status, 200);
    std::ifstream in(dir + "/000001.json");
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const std::string url = url_of("a secret picture");
    CHECK(text.find(url.substr(url.find(',') + 1)) == std::string::npos);
    const json logged =
        json::parse(text).at("request").at("messages").at(0).at("content").at(1).at("image_url").at("url");
    CHECK_EQ(logged.at("bytes").get<size_t>(), url.size());
    CHECK_EQ(logged.at("sha256").get<std::string>(), server::sha256_hex(url.data(), url.size()));
    std::filesystem::remove_all(dir);
    std::printf("the request log keeps an image as %s\n", logged.dump().c_str());
  }
  {   // 21: a body of 110 MB
    Fixture f(0);
    json body = {{"model", "mock-model"},
                 {"messages", json::array({turn("user", json::array({image("bad and large")}))})},
                 {"padding", std::string(size_t(110) << 20, 'x')}};
    httplib::Client c("127.0.0.1", f.server->bound_port());
    c.set_read_timeout(60);
    const auto r = c.Post("/v1/chat/completions", body.dump(), "application/json");
    CHECK(r && r->status == 400);
    CHECK(r->body.find("cannot decode 'bad and large'") != std::string::npos);
    std::printf("a body of 110 MB read, its image refused by its header\n");
  }
  {   // 22: the trace's images span, at a collector stub
    httplib::Server stub;
    std::mutex mu;
    std::vector<json> spans;   // mu
    stub.Post("/v1/traces", [&](const httplib::Request& q, httplib::Response& r) {
      const json body = json::parse(q.body);
      const std::lock_guard<std::mutex> lock(mu);
      for (const json& rs : body.at("resourceSpans"))
        for (const json& ss : rs.at("scopeSpans"))
          for (const json& s : ss.at("spans")) spans.push_back(s);
      r.set_content("{}", "application/json");
    });
    const int port = stub.bind_to_any_port("127.0.0.1");
    std::thread listen([&] { stub.listen_after_bind(); });
    json images;
    {
      Fixture f(0, true, 1, model::qwen4::chat_format(), [&](server::Options& o) {
        o.metrics = true;
        o.otlp_traces_endpoint = "http://127.0.0.1:" + std::to_string(port);
      });
      CHECK_EQ(f.chat(json::array({turn("user", json::array({image("sleep a"), image("b")}))})).status, 200);
      (void)comes([&] {
        const std::lock_guard<std::mutex> lock(mu);
        for (const json& s : spans)
          if (s.at("name") == "images") images = s;
        return !images.is_null();
      });
    }
    stub.stop();
    listen.join();
    CHECK(!images.is_null());
    const auto value = [&](const char* key) {
      for (const json& a : images.at("attributes"))
        if (a.at("key") == key) return a.at("value");
      return json();
    };
    CHECK_EQ(value("b70.images.count").at("intValue").get<std::string>(), std::string("2"));
    CHECK_EQ(value("b70.images.encoded").at("intValue").get<std::string>(), std::string("2"));
    CHECK(value("b70.images.decode_ms").at("doubleValue").get<double>() >= 250);
    std::printf("trace: the images span %s\n", images.at("attributes").dump().c_str());
  }
  {   // 25: Mistral 5's format, serial and two requests: ids between the lines of an image's tokens
    const mqb::chat::Format& mistral = model::mistral5::chat_format();
    Fixture serial(0, true, 1, mistral), batched(0, true, 2, mistral);
    const auto conv = [](std::initializer_list<const char*> names) {
      json parts = json::array({text("see")});
      for (const char* name : names) parts.push_back(image(name));
      return json::array({turn("user", parts)});
    };
    std::vector<uint32_t> tall;   // what stands for an image of 128 lines
    for (uint32_t h = 0; h < 128; ++h)
      tall.insert(tall.end(), {kMistralPad, kMistralPad, h + 1 < 128 ? kMistralBreak : kMistralEnd});
    for (Fixture* f : {&serial, &batched}) {
      const Reply none = f->tokenize(conv({})), one = f->tokenize(conv({"tall a"}));
      CHECK(none.status == 200 && one.status == 200);
      CHECK_EQ(one.prompt_ids.size(), none.prompt_ids.size() + tall.size());
      CHECK(!std::ranges::search(one.prompt_ids, tall).empty());
      const Reply read = f->chat(conv({"tall a"}));
      CHECK_EQ(read.status, 200);
      CHECK(read.prompt_ids == one.prompt_ids);

      // three of them: 768 tokens and three ends fit the 1,024 positions, with the ids between their lines they do not
      const std::string over = "prompt is " + std::to_string(none.prompt_ids.size() + 3 * tall.size()) +
                               " tokens with its 3 images; max_model_len is 1024";
      const int headers = f->fake->headers, decodes = f->fake->decodes;
      const json three = conv({"tall b", "tall c", "tall d"});
      for (const Reply& r : {f->chat(three), f->tokenize(three)}) {
        CHECK_EQ(r.status, 400);
        CHECK(r.error.find(over) != std::string::npos);
      }
      CHECK_EQ(f->fake->headers - headers, 6);
      CHECK_EQ(f->fake->decodes.load(), decodes);
      std::printf("mistral: an image of 128 lines is %zu ids; three are refused by their headers: %s\n", tall.size(),
                  over.c_str());
    }
  }
  return 0;
}
