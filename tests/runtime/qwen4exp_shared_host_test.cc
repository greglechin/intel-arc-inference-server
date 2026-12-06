// A second pair of cards loaded over the first's host tables (load_qwen4exp's host_share), on the two cards of the
// test machine: the stand-in for four cards. Per mode (tp, pp), at --layers N with half of every layer's experts in
// the host mirrors: the second load owns no host table of its own (the n-gram table's ranges, the embedding and each
// mirror are the first's), and the same prompt then the same 24 greedy ids on each engine, one engine at a time, give
// bitwise equal logits and ids. The experts run on the CPU (--host-experts cpu): the second engine's route is built on the
// first's CPU pool, and the host memory the second load takes is printed against the first's.
//   qwen4exp_shared_host_test <checkpoint> <ids> [layers 6]
// Exit 77 (SKIP) with one GPU or without the checkpoint.
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "check.h"
#include "runtime/qwen4exp/qwen4exp_sizes.h"
#include "runtime/qwen4exp/qwen4exp_tp_engine.h"
#include "runtime/qwen4exp_rig.h"

namespace rq = runtime::qwen4exp;

namespace {
void check_shared(const loader::Q4LoadedModel& a, const loader::Q4LoadedModel& b) {
  CHECK_EQ(a.parts.size(), b.parts.size());
  CHECK(a.parts[0].embed && a.parts[0].embed.get() == b.parts[0].embed.get());
  CHECK_EQ(a.ple.s.size(), b.ple.s.size());
  for (size_t i = 0; i < a.ple.s.size(); ++i) CHECK(a.ple.s[i].get() == b.ple.s[i].get());
  for (size_t i = 0; i < a.ple.q.size(); ++i) CHECK(a.ple.q[i].get() == b.ple.q[i].get());
  CHECK(a.ple.ptrs.get() != b.ple.ptrs.get());   // each pair's own pointer table, on its own device
  size_t mirrors = 0;
  for (size_t p = 0; p < a.parts.size(); ++p) {
    CHECK_EQ(a.parts[p].layers.size(), b.parts[p].layers.size());
    for (size_t l = 0; l < a.parts[p].layers.size(); ++l) {
      CHECK(a.parts[p].layers[l].mirror.get() == b.parts[p].layers[l].mirror.get());
      CHECK(a.parts[p].layers[l].gate_up.get() != b.parts[p].layers[l].gate_up.get());   // VRAM stays the pair's own
      mirrors += a.parts[p].layers[l].mirror != nullptr;
    }
  }
  CHECK(mirrors > 0);
  std::printf("shared host: embedding, %zu n-gram ranges and %zu expert mirrors are the first load's\n",
              a.ple.q.size() + a.ple.s.size(), mirrors);
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: qwen4exp_shared_host_test <checkpoint> <ids> [layers]\n");
    return 2;
  }
  std::string why;
  const std::string snap = qwen4exp_rig::qwen4exp_snapshot(argv[1], &why);
  if (snap.empty()) {
    std::printf("SKIP: %s\n", why.c_str());
    return 77;
  }
  const uint32_t layers = argc > 3 ? uint32_t(std::atoi(argv[3])) : 6;
  qwen4exp_rig::Rig rig;
  qwen4exp_rig::open(rig, 1);
  if (l0::Context::gpu_count() < 2) {
    std::printf("SKIP: one GPU\n");
    return 77;
  }
  qwen4exp_rig::open(rig, 2);
  const uint32_t max_len = 16384;
  const model::Qwen4ExpDesc d = loader::qwen4exp_checkpoint_desc(snap, layers, false);
  std::vector<uint32_t> ids = qwen4exp_rig::read_ids(argv[2], d.vocab);
  CHECK(ids.size() >= 48);
  ids.resize(48);
  const std::array<size_t, runtime::kPpDevices> caps = {rig.c0->memory_bytes(), rig.c1->memory_bytes()};
  const size_t reserve = size_t(runtime::kDefaultReserveGb * 1e9);
  const char* forced = "random:0.5:7";   // half of every layer's experts in the host mirrors

  for (const std::string mode : {"tp", "pp"}) {
    const size_t avail0 = loader::q4_mem_available();
    size_t avail1 = avail0, avail2 = avail0;
    std::vector<std::vector<uint32_t>> out;
    std::vector<std::vector<float>> first_logits;
    loader::Q4LoadedModel* kept = nullptr;
    std::unique_ptr<rq::Qwen4ExpTpEngine> tp[2];
    std::unique_ptr<rq::Qwen4ExpEngine> pp[2];
    for (uint32_t g = 0; g < 2; ++g) {
      if (mode == "tp") {
        const model::Q4Placement pl = model::Q4Placement::tp2(d, model::Q4TpEnds::Split);
        const rq::ExpertBudget b = rq::tp_expert_budget(d, pl, max_len, true, false, true, caps, reserve);
        const rq::ExpertTier t0 = rq::tp_fill_tier(d, b, 0, nullptr, forced), t1 = rq::tp_fill_tier(d, b, 1, nullptr, forced);
        loader::Q4LoadedModel m = loader::load_qwen4exp(
            rig.ctx, snap, max_len, pl, loader::LmHeadForm::Int8, layers, false, &t0, &t1, rq::kPfC, false, false, false,
            "", g ? &tp[0]->model() : nullptr);
        tp[g] = std::make_unique<rq::Qwen4ExpTpEngine>(*rig.c0, *rig.c1, std::move(m), max_len, rq::Q4TpOptions{},
                                                       rq::CpuExperts::Mode::All, nullptr,
                                                       g ? tp[0]->cpu_experts() : nullptr);
        CHECK(tp[g]->cpu_experts() != nullptr);
        if (g) CHECK(tp[1]->cpu_experts()->same_pool(*tp[0]->cpu_experts()));
        if (g) check_shared(tp[0]->model(), tp[1]->model());
        tp[g]->reset();
        tp[g]->ingest(ids);
        first_logits.push_back(tp[g]->read_logits());
        out.push_back(tp[g]->generate(24));
        (g ? avail2 : avail1) = loader::q4_mem_available();
      } else {
        const model::Q4Placement pl = model::Q4Placement::two(d, rq::pp_split(d, max_len, true, false, true).split);
        const rq::ExpertTier t = rq::fill_tier(d, rq::expert_budget(d, pl, max_len, true, false, true, caps, reserve),
                                               nullptr, forced);
        loader::Q4LoadedModel m = loader::load_qwen4exp(
            rig.ctx, snap, max_len, pl, loader::LmHeadForm::Int8, layers, false, &t, nullptr, rq::kPfC, false, false,
            false, "", g ? &pp[0]->model() : nullptr);
        pp[g] = std::make_unique<rq::Qwen4ExpEngine>(rig.ctx, std::move(m), max_len, false, runtime::PipelineOptions{},
                                                     runtime::CaptureOptions{}, rq::CpuExperts::Mode::All, nullptr,
                                                     g ? pp[0]->cpu_experts() : nullptr);
        CHECK(pp[g]->cpu_experts() != nullptr);
        if (g) CHECK(pp[1]->cpu_experts()->same_pool(*pp[0]->cpu_experts()));
        if (g) check_shared(pp[0]->model(), pp[1]->model());
        pp[g]->reset();
        pp[g]->ingest(ids);
        first_logits.push_back(pp[g]->read_logits());
        out.push_back(pp[g]->generate(24));
        (g ? avail2 : avail1) = loader::q4_mem_available();
      }
    }
    (void)kept;
    const double first_gb = (double(avail0) - double(avail1)) / 1e9, second_gb = (double(avail1) - double(avail2)) / 1e9;
    std::printf("%s: host memory taken: first load %.2f GB, second load %.2f GB (MemAvailable)\n", mode.c_str(), first_gb,
                second_gb);
    CHECK(second_gb < first_gb / 4);
    CHECK(first_logits[0] == first_logits[1]);
    CHECK(out[0] == out[1]);
    std::printf("%s: the second pair's prompt logits and 24 greedy ids are bitwise the first's\n", mode.c_str());
  }
  std::printf("qwen4exp_shared_host_test OK\n");
  return 0;
}
