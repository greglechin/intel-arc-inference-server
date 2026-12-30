#include "mqb/experts/experts.h"

#include <print>
#include <string>
#include <utility>

#include "l0/error.h"
#include "mqb/experts/lines.h"

namespace mqb::experts {

Experts::Experts(l0::Context& ctx, const Part& part, const Settings& settings,
                 std::function<void(const std::vector<uint64_t>&)> changed)
    : ctx_(ctx), part_(part), settings_(settings), layers_(uint32_t(part.layers.size())), changed_(std::move(changed)),
      ahead_(std::make_unique<Ahead>(ctx, part, size_t(settings.copy_piece_mb) << 20)),
      events_(std::make_unique<l0::SyncEventPool>(ctx, std::vector<const l0::Context*>{&ctx}, 2 * layers_)) {}

void Experts::moved() {
  if (lend_->replan) {   // a segment's experts moved in every level: the read ahead copies what is left in host memory
    ahead_->plan_levels(lend_->at);
    lend_->replan = false;
  }
  changed_(lend_->rows());
}

void Experts::lend(const Tier& tier, Walks walks, const std::vector<Region>& scratch,
                   std::span<const std::vector<std::pair<void*, size_t>>> requests, const mnemosyne::ElasticKv* pool) {
  if (!settings_.lends(Memory::Requests) || requests.size() < 2) requests = {};   // a copy's one request is never idle beside another
  if (!settings_.lends(Memory::Pool)) pool = nullptr;
  std::vector<std::vector<std::pair<void*, size_t>>> segments;
  for (uint32_t j = 0; pool && j < pool->segments(); ++j) segments.push_back(pool->segment_runs(j));
  lend_ = std::make_unique<Lend>(ctx_, part_, tier, walks,
                                 settings_.lends(Memory::Prompt) ? scratch : std::vector<Region>{}, ahead_->list, segments,
                                 pool ? pool->borrowed() : 0);
  ahead_->plan_levels(lend_->at);
  // Every layer's experts in host memory are read once, through the two buffers: a first prompt would pay the first
  // reads of that memory (a prompt of 4,511 ids 6.6 s, later ones about 2 s).
  if (ahead_->stage[0]) {   // some experts lie in host memory
    ahead_->read_all();
    ZE_CHECK(zeCommandListHostSynchronize(ahead_->list, UINT64_MAX));
  }
  // from the load on, so that a first prompt holds what every later one does; behind the read, which went through
  // buffers the copies land in
  lend_->fill_now();
  for (const auto& buffers : requests) {
    std::vector<Region> at;
    for (const auto& [ptr, bytes] : buffers) at.push_back({ptr, bytes});
    requests_.push_back({.group = lend_->add_request(at), .lent = true, .free = false});
    lend_->lend_request(requests_.back().group);
  }
  moved();
  Held h{.card = ctx_.index(), .source = tier.source, .all = size_t(tier.layers) * tier.experts,
         .segments = lend_->segs_.size(), .lent = lend_->copies.size() / 2, .narrow = walks.narrow,
         .requests = requests_.size()};
  for (uint32_t l = 0; l < tier.layers; ++l) h.resident += tier.n_vram(l);
  for (const auto& g : lend_->segs_) h.in_segments += g.copies.size() / 2;
  for (const auto& g : lend_->reqs_) h.in_requests += g.copies.size() / 2;
  // a copy's class says which prompts leave it where it lies: two blocks an expert
  for (const auto& c : lend_->copies) h.kept += c.cls >= 1, h.tails += c.cls >= 2;
  h.kept /= 2, h.tails /= 2;
  for (const std::string& line : lines(h)) std::print(stderr, "{}\n", line);
}

std::vector<Experts::Region> Experts::buffers() const {
  std::vector<Region> r;
  if (ahead_->buffer > 0)
    for (const auto& b : ahead_->stage) r.push_back({b->ptr(), b->size(), true});
  return r;
}

bool Experts::waits() const {
  if (!lend_) return false;
  if (lend_->ready()) return true;
  for (const Request& r : requests_)
    if (r.free) return true;
  return false;
}

void Experts::settle() {
  if (!lend_) return;
  bool now = lend_->lend();
  for (Request& r : requests_)
    if (r.free) {
      lend_->lend_request(r.group);
      r.lent = now = true;
      r.free = false;
    }
  if (now) moved();
}

bool Experts::claim(uint32_t request) {
  if (request >= requests_.size()) return false;
  Request& r = requests_[request];
  r.free = false;
  if (!r.lent) return false;
  r.lent = false;
  lend_->reclaim_request(r.group);
  moved();
  return true;
}

void Experts::free(uint32_t request) {
  if (request < requests_.size() && !requests_[request].lent) requests_[request].free = true;
}

void Experts::take_scratch(bool ahead, uint32_t walk) {
  if (!lend_) return;
  if (lend_->reclaim(ahead, walk)) moved();
  ahead_->use_level(lend_->level_);
}

void Experts::give_scratch() {
  if (lend_) lend_->fill();
}

void Experts::unlend_segment(uint32_t segment) {
  if (!lend_) return;
  lend_->unlend_segment(segment);
  moved();
}

void Experts::lend_segment(uint32_t segment) {
  if (lend_) lend_->lend_segment(segment);
}

void Experts::begin_walk() { ahead_->reset(); }

View Experts::shared(bool first, bool last, bool defer) { return ahead_->view(first, last, defer); }

View Experts::alone() {
  View r = ahead_->view(true, true);
  r.ev = events_.get();
  for (uint32_t i = 0; i < 2 * layers_; ++i) events_->host_reset(i);
  return r;
}

size_t Experts::bytes() const {
  return (ahead_->stage[0] ? 2 * ahead_->buffer : 0) + (ahead_->rows ? ahead_->rows->size() : 0);
}

}  // namespace mqb::experts
