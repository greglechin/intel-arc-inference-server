// The order of a step through a layer of routed experts (mqb/blocks/expert_layer.h), on a recorder that writes it down: a
// model's own launches stand between the hand-off to the CPU and the first product, with and without experts on the CPU,
// and without them the step is the same but for them.
#include <cstdio>
#include <string>
#include <vector>

#include "check.h"
#include "mqb/blocks/expert_layer.h"
#include "mqb/blocks/recorder.h"

namespace {
using namespace mqb::blocks;
using Trace = std::vector<std::string>;

struct Notes final : Recorder {
  Trace seen;
  void run(const Binding& b, const ArgList&) override { seen.push_back(b.entry); }
  void copy(void*, const void*, size_t) override { seen.push_back("copy"); }
  void signal(ze_event_handle_t) override { seen.push_back("signal"); }
  void wait(ze_event_handle_t) override { seen.push_back("wait"); }
  void reset(ze_event_handle_t) override { seen.push_back("reset"); }
};

struct Form final : ExpertFormat {
  Bytes bytes(const ExpertWidths&) const override { return {4, 4}; }
  Binding bind(ExpertPart part, const ExpertStep&) const override {
    return {.entry = part == ExpertPart::Plan ? "plan" : part == ExpertPart::Up ? "up" : part == ExpertPart::Down ? "down" : "finish"};
  }
  void before_up(const ExpertStep&, Recorder& to) const override { to.run({.entry = "before up"}, {}); }
  void before_down(const ExpertStep&, Recorder& to) const override { to.run({.entry = "before down"}, {}); }
};

Trace order(ExpertRows::Order planned, bool cpu, bool between) {
  static const Form form;
  Notes to;
  ExpertStep s;
  s.rows = {.rows = 1, .order = planned, .cpu = cpu};
  s.weights.format = &form;
  if (between) s.between = [&] { to.run({.entry = "between"}, {}); };
  ExpertLayer::step(s, {.bind = {.entry = "route"}}, to, [&](const Binding& b, const ArgList& a) { to.run(b, a); });
  return to.seen;
}
}  // namespace

int main() {
  using Order = ExpertRows::Order;
  CHECK((order(Order::Each, false, true) == Trace{"route", "between", "before up", "up", "before down", "down"}));
  CHECK((order(Order::Planned, true, true) == Trace{"reset", "route", "signal", "between", "before up", "plan", "up", "before down",
                                                    "wait", "down", "finish"}));
  for (const Order o : {Order::Each, Order::Once, Order::Planned})
    for (const bool cpu : {false, true}) {
      Trace with = order(o, cpu, true);
      CHECK_EQ(std::erase(with, "between"), size_t(1));
      CHECK(with == order(o, cpu, false));
    }
  std::printf("expert_layer_test: a model's launches between the hand-off and the products OK\n");
  return 0;
}
