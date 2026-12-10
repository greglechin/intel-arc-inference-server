#pragma once

// b70-serve's vision side (server::VisionIface) for the Qwen family (Qwen3.8-27B, Qwen3.8-Flash-Next, Qwen4-35B-A3B):
// an image part's data URL decoded and preprocessed on the host (src/vision: transformers'
// Qwen2VLImageProcessorFast), its patches encoded by the vision tower on card 0 (runtime::vision::VisionTower), and the
// features of the last images kept by the sha256 of their URL - a chat client sends the whole history every turn, and
// an image already seen is neither decoded nor encoded again.

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <format>
#include <list>
#include <memory>
#include <mutex>
#include <print>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/json.h"
#include "loader/snapshot.h"
#include "runtime/vision/vision_tower.h"
#include "server/images.h"
#include "server/prefix_disk.h"
#include "server/sha256.h"
#include "vision/image.h"

namespace cli {

// A tower's rows replace the image tokens' embedding rows, so they are as wide as the served model's hidden size: a
// tower of another model (--vision P) would put rows of another width in the prompt. `flag`: "--vision P".
inline void check_tower_width(const std::string& flag, uint32_t tower_width, uint32_t model_hidden) {
  if (tower_width != model_hidden)
    throw std::runtime_error(flag + ": its vision tower writes image rows " + std::to_string(tower_width) +
                             " wide, and the served model's hidden size is " + std::to_string(model_hidden) +
                             "; give --vision the served model's own release, whose tower writes its width");
}

class VisionSide : public server::VisionIface {
 public:
  // the features kept: about 60 images of 1,920 x 1,080 (2,040 tokens, 8.4 MB each)
  static constexpr size_t kKeptBytes = size_t(512) << 20;

  // `max_pixels`: the largest image the processor sizes to (--vision-max-pixels; it lowers preprocessor_config.json's
  // longest_edge); the tower's scratch holds that many pixels' patches. `min_pixels`: the smallest image
  // (--vision-min-pixels; a smaller one is scaled up to it, as transformers' min_pixels does), 0: the checkpoint's
  // shortest_edge.
  // The scale-up rounds each side up to the patch grid, so an image may come out a little over max_pixels when the two
  // are close; encode() refuses it.
  static vision::ProcessorConfig config(const std::string& snapshot, uint32_t max_pixels, uint32_t min_pixels = 0) {
    vision::ProcessorConfig c = vision::processor_config(snapshot);
    const uint32_t token = c.patch * c.merge * c.patch * c.merge;
    if (min_pixels != 0) {
      if (min_pixels < token)
        throw std::runtime_error("--vision-min-pixels " + std::to_string(min_pixels) + " is below one image token's " +
                                 std::to_string(token) + " pixels; give at least that");
      c.min_pixels = min_pixels;
    }
    c.max_pixels = std::min(c.max_pixels, max_pixels);
    if (c.max_pixels < c.min_pixels) {
      if (min_pixels != 0)
        throw std::runtime_error("--vision-min-pixels " + std::to_string(min_pixels) + " is above the largest image, " +
                                 std::to_string(c.max_pixels) + " pixels; lower it or raise --vision-max-pixels");
      throw std::runtime_error("--vision-max-pixels " + std::to_string(max_pixels) + " is below the image " +
                               "processor's smallest image, " + std::to_string(c.min_pixels) +
                               " pixels; give at least that");
    }
    return c;
  }
  // What the prefix cache's disk tier adds to its namespace when images are on: an image's tokens are keyed by the
  // digest of the patches the tower saw, which does not name the tower that encoded them or the sizes the processor
  // was set to, so a restart with another tower or other limits starts its own namespace. The tower's directory is
  // named by its path and its files (server::disk_snapshot_hash, as the model's own part): a tower exported into the
  // same directory again, or an edited preprocessor_config.json, is another tower.
  static std::string cache_identity(const std::string& snapshot, uint32_t max_pixels, uint32_t min_pixels) {
    const vision::ProcessorConfig c = config(snapshot, max_pixels, min_pixels);
    return " vision " + std::filesystem::weakly_canonical(snapshot).string() +
           std::format(" files {:016x}", server::disk_snapshot_hash(snapshot)) + " pixels " +
           std::to_string(c.min_pixels) + "-" + std::to_string(c.max_pixels);
  }
  // check_tower_width for `snapshot`'s tower (vision_config.out_hidden_size) and the model served from
  // `model_snapshot` (config.json's text_config.hidden_size, or the top level's in a text-only export)
  static void check_width(const std::string& flag, const std::string& snapshot, const std::string& model_snapshot) {
    const common::json::Value cfg = loader::read_json(model_snapshot + "config.json");
    const common::json::Value* text = cfg.find("text_config");
    const common::json::Value* hidden = (text != nullptr && text->is_object() ? *text : cfg).find("hidden_size");
    if (hidden == nullptr || !hidden->is_number())
      throw std::runtime_error(flag + ": " + model_snapshot + "config.json gives no hidden_size, the width the " +
                               "vision tower's rows must have");
    check_tower_width(flag, runtime::vision::vision_desc(snapshot).out_hidden, uint32_t(hidden->num()));
  }
  static uint32_t max_patches(const vision::ProcessorConfig& c) { return c.max_pixels / (c.patch * c.patch); }
  // what the tower takes on its card (weights and scratch): the VRAM the planner keeps off device 0
  // (cli::qwen4exp::DecodeArgs::vision_bytes)
  // The scratch holds the largest image's patches, so min_pixels only has to be valid (config's refusals), not planned.
  static size_t planned_bytes(const std::string& snapshot, uint32_t max_pixels, uint32_t min_pixels = 0) {
    const runtime::vision::VisionDesc d = runtime::vision::vision_desc(snapshot);
    return runtime::vision::weight_bytes(d) +
           runtime::vision::scratch_bytes(d, max_patches(config(snapshot, max_pixels, min_pixels)));
  }

  VisionSide(l0::Context& ctx, const std::string& snapshot, uint32_t image_token_id, uint32_t max_pixels,
             uint32_t min_pixels = 0)
      : cfg_(config(snapshot, max_pixels, min_pixels)),
        desc_(runtime::vision::vision_desc(snapshot)),
        tower_(ctx, snapshot, desc_, max_patches(cfg_)),
        pad_(image_token_id) {}

  Image encode(const std::string& url) override {
    const std::array<uint8_t, 32> key = server::sha256(url.data(), url.size());
    const std::lock_guard<std::mutex> lock(mu_);   // one tower; the scheduler's requests encode on their own threads
    for (auto it = kept_.begin(); it != kept_.end(); ++it)
      if (it->first == key) {
        kept_.splice(kept_.begin(), kept_, it);
        return it->second;
      }
    const vision::Patches p = vision::preprocess(vision::decode_image(vision::decode_data_url(url)), cfg_);
    if (uint64_t(p.grid_t) * p.grid_h * p.grid_w > max_patches(cfg_))
      throw std::invalid_argument("the image is sized to " + std::to_string(p.grid_h * cfg_.patch) + " x " +
                                  std::to_string(p.grid_w * cfg_.patch) + " pixels, over --vision-max-pixels " +
                                  std::to_string(cfg_.max_pixels) + ": send a smaller image or lower " +
                                  "--vision-min-pixels");
    auto features = std::make_shared<std::vector<uint16_t>>(size_t(p.tokens(cfg_.merge)) * desc_.out_hidden);
    tower_.encode(p.bf16.data(), p.grid_t, p.grid_h, p.grid_w, features->data());
    std::print(stderr, "vision: an image of {:d} x {:d} patches, {:d} tokens, encoded in {:.1f} ms\n", p.grid_h,
               p.grid_w, p.tokens(cfg_.merge), tower_.last_ms());
    kept_.emplace_front(key, Image{p.grid_t, p.grid_h, p.grid_w, p.digest, std::move(features)});
    bytes_ += kept_.front().second.features->size() * 2;
    while (bytes_ > kKeptBytes && kept_.size() > 1) {
      bytes_ -= kept_.back().second.features->size() * 2;
      kept_.pop_back();
    }
    return kept_.front().second;
  }
  uint32_t pad_id() const override { return pad_; }
  uint32_t merge() const override { return cfg_.merge; }
  const vision::ProcessorConfig& processor() const { return cfg_; }
  size_t device_bytes() const { return tower_.device_bytes(); }

 private:
  vision::ProcessorConfig cfg_;
  runtime::vision::VisionDesc desc_;
  runtime::vision::VisionTower tower_;
  uint32_t pad_;
  std::mutex mu_;
  std::list<std::pair<std::array<uint8_t, 32>, Image>> kept_;   // most recently used first
  size_t bytes_ = 0;
};

}  // namespace cli
