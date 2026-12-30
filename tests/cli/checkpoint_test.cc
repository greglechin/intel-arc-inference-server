// A snapshot in Hugging Face's layout and one in Mistral's (params.json, tekken.json, consolidated*.safetensors): each
// resolves, says what the registry asks, opens its weights through its own index, and has an identity and a vocabulary
// id. A release without a generation_config.json ends and samples as the model's settings state. Host only.
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

#include <unistd.h>

#include "check.h"
#include "cli/checkpoint.h"
#include "mqb/loader/checkpoint.h"
#include "mqb/loader/snapshot_layout.h"
#include "mqb/serve/generation_config.h"
#include "mqb/speculation/sessions/session_record.h"
#include "server/export_digest.h"
#include "server/openai.h"

namespace {

void write(const std::string& path, const std::string& text) { std::ofstream(path, std::ios::binary) << text; }

// One tensor "t" of four bytes.
void write_weights(const std::string& path) {
  const std::string header = R"({"t":{"dtype":"I32","shape":[1],"data_offsets":[0,4]}})";
  const uint64_t n = header.size();
  write(path, std::string(reinterpret_cast<const char*>(&n), 8) + header + std::string("\1\2\3\4", 4));
}

template <class F>
std::string refusal(F f) {
  try {
    f();
  } catch (const std::runtime_error& e) {
    return e.what();
  }
  return "";
}

const char* const kTekken = R"({"config": {"default_vocab_size": 5, "default_num_special_tokens": 2},
  "vocab": [{"rank": 1, "token_bytes": "Yg=="}, {"rank": 0, "token_bytes": "YQ=="}, {"rank": 2, "token_bytes": "Yw=="}],
  "special_tokens": [{"rank": 0, "token_str": "<unk>"}, {"rank": 1, "token_str": "<s>"}]})";

}  // namespace

int main() {
  const std::string root = "/tmp/b70_checkpoint_test." + std::to_string(::getpid());
  const std::string hub = root + "/hub", mistral = root + "/mistral", both = root + "/both";
  for (const std::string& d : {hub, mistral, both}) std::filesystem::create_directories(d);

  write(hub + "/config.json", R"({"model_type": "a", "architectures": ["A"], "text_config":
                                   {"hidden_size": 8, "num_hidden_layers": 2, "vocab_size": 5}})");
  write(hub + "/model.safetensors.index.json", R"({"weight_map": {"t": "model-1.safetensors"}})");
  write_weights(hub + "/model-1.safetensors");
  write(mistral + "/params.json", R"({"dim": 16, "n_layers": 3, "vocab_size": 7})");
  write(mistral + "/consolidated.safetensors.index.json", R"({"weight_map": {"t": "consolidated-00001-of-00001.safetensors"}})");
  write_weights(mistral + "/consolidated-00001-of-00001.safetensors");
  write(mistral + "/tekken.json", kTekken);

  {
    const cli::Checkpoint c(mqb::loader::resolve_snapshot(hub));
    const model::CheckpointFacts f = c.facts();
    CHECK(f.model_type == "a" && f.architecture == "A" && f.name == "hub");
    CHECK(f.hidden == 8 && f.layers == 2 && f.vocab == 5);
    CHECK(mqb::loader::tokenizer_file(hub).ends_with("/tokenizer.json"));
  }
  {
    const std::string dir = mqb::loader::resolve_snapshot(mistral);
    const cli::Checkpoint c(dir);
    const model::CheckpointFacts f = c.facts();
    CHECK(f.model_type == "mistral" && f.architecture.empty() && f.name == "mistral");
    CHECK(f.hidden == 16 && f.layers == 3 && f.vocab == 7);
    CHECK(mqb::loader::tokenizer_file(dir).ends_with("/tekken.json"));
    CHECK_EQ(mqb::loader::Checkpoint::open(dir)->files().tensors().size(), size_t(1));

    const std::string was = server::snapshot_export_digest(dir);
    CHECK_EQ(was.size(), size_t(64));
    write(mistral + "/params.json", R"({"dim": 16, "n_layers": 4, "vocab_size": 7})");
    CHECK(server::snapshot_export_digest(dir) != was);
  }
  // a folder with both files is Hugging Face's
  write(both + "/config.json", R"({"model_type": "a"})");
  write(both + "/params.json", R"({"dim": 16})");
  CHECK(cli::Checkpoint(mqb::loader::resolve_snapshot(both)).facts().model_type == "a");
  CHECK(refusal([&] { (void)mqb::loader::resolve_snapshot(root); }).contains("config.json"));

  // the vocabulary's id: the order of the file's entries is not part of it, their ids are
  {
    using mqb::speculation::SessionRecord;
    const std::string id = SessionRecord::vocab_id(mistral + "/tekken.json");
    CHECK_EQ(id.size(), size_t(16));
    std::string other = kTekken;
    const std::string a = R"({"rank": 1, "token_bytes": "Yg=="})", b = R"({"rank": 0, "token_bytes": "YQ=="})";
    other.replace(other.find(a), a.size() + 2 + b.size(), b + ", " + a);
    write(both + "/tekken.json", other);
    CHECK_EQ(SessionRecord::vocab_id(both + "/tekken.json"), id);
    other.replace(other.find("Yw=="), 4, "ZA==");
    write(both + "/tekken.json", other);
    CHECK(SessionRecord::vocab_id(both + "/tekken.json") != id);
  }

  // what ends an answer and what samples one
  {
    const mqb::chat::Sampling stated{.release = mqb::chat::Release{.end_id = 2, .temperature = 0.5, .min_p = 0.005}};
    const auto config = mqb::serve::generation_config(mistral + "/", stated);
    CHECK(config.source == "the model's settings");
    CHECK(server::generation_eos_ids(config.values) == std::vector<uint32_t>{2});
    const server::Sampling s = server::generation_sampling(config.values);
    CHECK(!s.greedy && s.temperature == 0.5f && s.top_p == 1.0f && s.top_k == 0 && s.min_p == 0.005f);
    // the checkpoint's own file wins; without it and without a word of the settings the start is refused
    write(both + "/generation_config.json", R"({"eos_token_id": [4, 5], "do_sample": true, "top_k": 9})");
    const auto own = mqb::serve::generation_config(both + "/", stated);
    CHECK(server::generation_eos_ids(own.values) == (std::vector<uint32_t>{4, 5}));
    CHECK(server::generation_sampling(own.values).top_k == 9);
    CHECK(refusal([&] { (void)mqb::serve::generation_config(mistral + "/", {}); }).contains("generation_config.json"));
  }
  std::filesystem::remove_all(root);
  std::puts("checkpoint_test OK");
  return 0;
}
