// The descriptor of Mistral 5 Nano Preview against the release's params.json: its blocks, its widths, and the refusals
// of a file that asks for another model. Host only. argv[1] = tests/model/mistral5/
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "common/json.h"
#include "model/mistral5/mistral5.h"

namespace {
using namespace model::mistral5;

std::string slurp(const std::string& path) {
  std::ifstream f(path);
  CHECK(f.good());
  std::stringstream s;
  s << f.rdbuf();
  return s.str();
}

// The file with `from` (its first place behind `after`) replaced is refused, and the refusal names `key`.
void refused(const std::string& text, const std::string& after, const std::string& from, const std::string& to,
             const std::string& key) {
  const size_t at = text.find(from, after.empty() ? 0 : text.find(after));
  CHECK(at != std::string::npos);
  std::string changed = text;
  changed.replace(at, from.size(), to);
  std::string what;
  try {
    (void)mistral5_desc(common::json::parse(changed));
  } catch (const std::runtime_error& e) {
    what = e.what();
  }
  if (!what.contains(key)) std::fprintf(stderr, "'%s' for '%s': \"%s\" does not name %s\n", to.c_str(), from.c_str(), what.c_str(), key.c_str());
  CHECK(what.contains(key));
}

}  // namespace

int main(int argc, char** argv) {
  CHECK(argc > 1);
  const std::string text = slurp(std::string(argv[1]) + "/params.json");
  const Mistral5Desc d = mistral5_desc(common::json::parse(text));

  CHECK_EQ(d.blocks.size(), size_t(40));
  uint32_t me = 0, se = 0, md = 0, m = 0;
  for (const Block& b : d.blocks) {
    const bool delta = b.mixer == Mixer::Delta;
    me += delta && b.feed == Feed::Experts;
    se += !delta && b.feed == Feed::Experts;
    md += delta && b.feed == Feed::Dense;
    m += delta && b.feed == Feed::None;
    CHECK(b.feed == Feed::None || b.feed_layer == b.mixer_layer + 1);
  }
  CHECK(me == 20 && se == 8 && md == 4 && m == 8);
  CHECK(d.delta_blocks() == 32 && d.sparse_blocks() == 8 && d.expert_blocks() == 28 && d.dense_blocks() == 4);
  std::vector<uint32_t> sparse, experts, dense;
  for (uint32_t k = 0; k < d.blocks.size(); ++k) {
    const Block& b = d.blocks[k];
    if (b.mixer == Mixer::Sparse) {
      CHECK_EQ(b.mixer_at, uint32_t(sparse.size()));
      sparse.push_back(b.mixer_layer);
    }
    if (b.feed == Feed::Experts) {
      CHECK_EQ(b.feed_at, uint32_t(experts.size()));
      experts.push_back(k);
    }
    if (b.feed == Feed::Dense) dense.push_back(b.feed_layer);
  }
  CHECK(sparse == (std::vector<uint32_t>{5, 12, 21, 30, 39, 48, 57, 64}));
  CHECK(dense == (std::vector<uint32_t>{1, 3, 69, 71}));
  CHECK(experts == (std::vector<uint32_t>{3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25, 27, 28, 29,
                                          30, 32, 33, 34, 36, 37}));

  CHECK(d.hidden == 3072 && d.vocab == 262144 && d.trained_max_len == 1048576 && d.streams == 3 && d.dense_inter == 12288);
  CHECK(d.q_heads == 16 && d.head_dim == 256 && d.q_n() == 4096 && d.scale_block == 32);
  CHECK(d.draft_layers == 1 && d.draft_depth == 3 && d.eps == 1e-5 && d.max_forget == 0.1 && d.act_clamp == 16);
  CHECK(d.delta.heads == 24 && d.delta.q_n() == 3072 && d.delta.k_n() == 9216 && d.delta.v_n() == 4608);
  CHECK(d.delta.gate_n() == 1536 && d.delta.conv == 4 && d.delta.updates == 3 && d.delta.conv_n() == 16896);
  CHECK(d.index.topk == 2048 && d.index.heads == 4 && d.index.dim == 128 && d.index.eps == 1e-6);
  CHECK(d.experts.count == 512 && d.experts.top == 10 && d.experts.hidden == 768 && d.experts.inter == 4096);
  CHECK(d.experts.shared_inter == 4096 && d.experts.scale == 3.16);

  refused(text, "", "\"M-M-M*", "\"M-M-X*", "'hybrid_layer_pattern' has 'X' at 4");
  refused(text, "", "\"M-M-M*", "\"M--MM*", "'-' at 2 without a mixer");
  refused(text, "", "\"M-M-M*", "\"MM-M*", "has 71 sublayers");
  refused(text, "", "\"M-M-M*", "\"M-M-*M", "'dsa.sharing' has 'off' at sublayer 4");
  refused(text, "", "\"mxfp4\"", "\"nvfp4\"", "experts_fake_quant");
  refused(text, "", "\"mamba2\"", "\"none\"", "output_gate");
  refused(text, "", "\"yarn\": null", "\"yarn\": {}", "'yarn'");
  refused(text, "", "\"squared_relu\"", "\"swiglu\"", "ffn_type");
  refused(text, "", "\"n_kv_heads\": 1", "\"n_kv_heads\": 2", "n_kv_heads");
  refused(text, "\"mtp\"", "\"topk\": 2048", "\"topk\": 1024", "mtp.dsa: 'topk'");
  refused(text, "", "\"n_qk_heads\"", "\"heads\"", "gdp: 'n_qk_heads' is missing");
  std::puts("mistral5_test OK");
  return 0;
}
