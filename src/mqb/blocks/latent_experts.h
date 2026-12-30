#pragma once
// Routed experts in a row narrower than the model's, two MXFP4 matrices around a squared ReLU, behind a sigmoid router
// (kernels/experts/latent.cl, latent_prompt.cl): the form as the shared expert layer asks it, and the launches around it.
// The router's product leaves a row's scores and its narrow row side by side.
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

#include "common/expert_fp.h"
#include "mqb/blocks/expert_layer.h"

namespace mqb::blocks {

class LatentExperts final : public ExpertFormat {
 public:
  // `cpu`: what computes one on the CPU; null: the card reads every expert itself.
  explicit LatentExperts(const experts::cpu::Expert* cpu = nullptr) : cpu_(cpu) {}

  // The words of a step's plan: 16, 4 for each distinct expert, one for each pair of a row and its expert.
  static constexpr uint32_t kSets = 640;
  static constexpr size_t kPlanBytes = (16 + 5 * size_t(kSets)) * 4;

  static std::string binary(const ExpertWidths& w, bool prompt = false, bool cpu = false) {
    return std::string(prompt ? "experts_latent_prompt_E" : "experts_latent_E") + std::to_string(w.experts) + "_T" +
           std::to_string(w.chosen) + "_L" + std::to_string(w.hidden) + "_I" + std::to_string(w.inter) + (cpu ? "_CPU" : "");
  }
  Bytes bytes(const ExpertWidths& w) const override {
    const size_t tile = common::expert_fp_tile_words(common::ExpertFpFormat::Mxfp4) * 4;
    return {size_t(w.inter / 16) * (w.hidden / 64) * tile, size_t(w.hidden / 16) * (w.inter / 64) * tile};
  }
  Binding bind(ExpertPart part, const ExpertStep& s) const override {
    const ExpertWidths& w = s.widths;
    const std::string v = binary(w, false, s.rows.cpu);
    const uint32_t m = s.rows.rows;
    switch (part) {
      case ExpertPart::Plan: return {v, "experts_latent_plan", 256, 1, m};
      case ExpertPart::Up: return {v, "experts_latent_up", 256, w.inter / 64, m * w.chosen, 1, true};
      case ExpertPart::Down: return {v, "experts_latent_down", 256, w.hidden / 32, m * w.chosen, 1, true};
      case ExpertPart::Finish: return {v, "experts_latent_finish", 256, 1, m};
    }
    std::unreachable();
  }
  // The first product reads a chunk's rows in place.
  void rows(const ExpertChunk&, Recorder&) const override {}
  bool products(const ExpertChunk& c, Recorder& to) const override {
    const std::string v = binary(c.widths, true);
    to.run({v, "experts_latent_prompt_up", 128, c.widths.inter / 128, c.listed, 1, true},
           args(c.table.items, c.table.rows, c.in, c.weights.first(), c.inner));
    to.run({v, "experts_latent_prompt_down", 128, c.widths.hidden / 128, c.listed, 1, true},
           args(c.table.items, c.inner, c.weights.first(), c.out));
    return false;
  }
  const experts::cpu::Expert* on_cpu(const ExpertWidths&) const override { return cpu_; }

  // `y`: the router's product, fp32 [rows][experts + hidden]; `x`: the experts' rows, rounded to E4M3 for 32 columns.
  static void enter(Recorder& to, const ExpertWidths& w, uint32_t rows, const void* y, void* x) {
    to.run({binary(w), "experts_latent_in", 128, 1, rows}, args(y, x));
  }
  static ExpertRouter router(const ExpertWidths& w, uint32_t rows, const void* y, const void* bias, bool cpu) {
    return {.bind = {binary(w, false, cpu), "experts_latent_route", 256, 1, rows}, .logits = y, .bias = bias};
  }
  // A step's last launch, behind the arguments the layer gives: the sums through an RMSNorm, bf16 [rows][hidden].
  static ArgList finish(ArgList sum, const ExpertMail* mail, const void* norm, void* x) {
    if (!mail) sum.ptr(nullptr).ptr(nullptr).ptr(nullptr).num(0).num(0);
    return sum.ptr(norm).ptr(x);
  }
  // A chunk's rows' sums: this card's part, then both cards' (`peer` null: one part is the whole) through the norm.
  static void sum(Recorder& to, const ExpertChunk& c, void* part) {
    to.run({binary(c.widths, true), "experts_latent_prompt_sum", 256, 1, c.rows}, args(c.routes, c.table.pairs, c.out, part));
  }
  static void norm(Recorder& to, const ExpertWidths& w, uint32_t rows, const void* part, const void* peer, const void* norm, void* x) {
    to.run({binary(w, true), "experts_latent_prompt_norm", 256, 1, rows}, args(part, peer, norm, x));
  }

 private:
  const experts::cpu::Expert* cpu_;
};

}  // namespace mqb::blocks
