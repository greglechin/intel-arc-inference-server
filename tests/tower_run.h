#pragma once
// A mqb::media_tower::Tower as its byte tests run it: one prepared picture a run, recorded into an immediate list of the test's own
// and waited for.
#include <chrono>
#include <cstdint>
#include <exception>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "mqb/media_tower/units.h"

class TowerRun {
 public:
  using Stages = std::vector<mqb::media_tower::Tower::Stage>;
  // `dim`: the values of a patch; `width`: of a row.
  TowerRun(l0::Context& card, mqb::media_tower::Tower& tower, uint32_t dim, uint32_t width)
      : tower_(tower), list_(l0::CmdList::immediate_async(card)), dim_(dim), width_(width) {}

  // The rows of `patches`, t x h x w of them; `ms`: the run's wall time.
  std::vector<uint16_t> operator()(std::vector<uint16_t> patches, uint32_t t, uint32_t h, uint32_t w,
                                   Stages* stages = nullptr) {
    mqb::media_tower::Input in;
    in.grid = {t, h, w};
    in.out = {t, h / 2, w / 2};
    in.dim = dim_;
    in.values = std::move(patches);
    std::vector<uint16_t> out(size_t(in.out.rows()) * width_);
    const mqb::media_tower::Input* const one = &in;
    uint16_t* const to = out.data();
    const auto t0 = std::chrono::steady_clock::now();
    tower_.record({&one, 1}, {&to, 1}, list_, stages);
    list_.host_synchronize();
    ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return out;
  }
  // The tower takes no picture of this grid.
  bool refuses(uint32_t t, uint32_t h, uint32_t w) {
    try {
      (*this)(std::vector<uint16_t>(size_t(t) * h * w * dim_), t, h, w);
    } catch (const std::exception&) {
      return true;
    }
    return false;
  }
  double ms = 0;

 private:
  mqb::media_tower::Tower& tower_;
  l0::CmdList list_;
  uint32_t dim_, width_;
};

inline const std::vector<uint16_t>& stage(const TowerRun::Stages& stages, const std::string& name) {
  for (const auto& s : stages)
    if (s.name == name) return s.rows;
  CHECK(!"a stage of this name");
  return stages.front().rows;
}
