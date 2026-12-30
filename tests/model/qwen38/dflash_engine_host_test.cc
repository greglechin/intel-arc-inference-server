// host only: where a drafter's taps are copied, without a device.
//
//   tap_sites: Qwen3.8's drafter taps the outputs of layers 5 / 19 / 33 / 47 / 61 (vLLM's
//      target_layer_id i -> aux index i + 1), so the verify list copies them after the input fold of layers
//      6 / 20 / 34 / 48 / 62; a tap of the last layer goes to the final norm's fold (site = layers); an empty,
//      unordered, repeated or out-of-range list is refused.
#include <cstdio>
#include <print>
#include <stdexcept>
#include <vector>

#include "check.h"
#include "model/qwen38/desc.h"
#include "model/qwen38/buffer_sizes.h"

namespace {

void tap_sites_case() {
  const model::ModelDesc& d = model::qwen38();
  const std::vector<std::vector<uint32_t>> s = model::q38::tap_sites(d, {5, 19, 33, 47, 61});
  CHECK(s.size() == size_t(d.layers) + 1);
  size_t n = 0;
  for (uint32_t site = 0; site <= d.layers; ++site) {
    n += s[site].size();
    const int want = site == 6 ? 0 : site == 20 ? 1 : site == 34 ? 2 : site == 48 ? 3 : site == 62 ? 4 : -1;
    if (want < 0) {
      CHECK(s[site].empty());
    } else {
      CHECK(s[site].size() == 1 && s[site][0] == uint32_t(want));
    }
  }
  CHECK(n == 5);
  // The last layer's output: the final norm's fold (site = layers); layer 0's output: layer 1's input fold.
  const auto last = model::q38::tap_sites(d, {0, d.layers - 1});
  CHECK(last[1].size() == 1 && last[1][0] == 0);
  CHECK(last[d.layers].size() == 1 && last[d.layers][0] == 1);
  int refused = 0;
  for (const std::vector<uint32_t>& bad : std::vector<std::vector<uint32_t>>{
           {}, {19, 5}, {5, 5}, {5, d.layers}, {d.layers + 3}}) {
    try {
      (void)model::q38::tap_sites(d, bad);
    } catch (const std::invalid_argument&) {
      ++refused;
    }
  }
  CHECK(refused == 5);
  std::print("tap_sites: Qwen3.8's taps 5/19/33/47/61 at the input folds of 6/20/34/48/62, 5 bad lists refused\n");
}

}  // namespace

int main() {
  tap_sites_case();
  std::print("dflash_engine_host_test OK\n");
  return 0;
}
