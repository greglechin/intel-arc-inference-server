#include "model/qwen4/load_check.h"

#include <algorithm>
#include <cstdlib>
#include <format>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "kernels/drafter/kernels.h"
#include "kernels/embedding/kernels.h"
#include "kernels/experts/kernels.h"
#include "kernels/kernels.h"
#include "kernels/lists.h"
#include "kernels/shapes.h"
#include "l0/cmdlist.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "model/qwen4/sizes.h"
#include "mqb/blocks/kernel_set.h"

namespace model::qwen4 {
namespace {

void check_pages(l0::Context& ctx, const Q4LoadedModel& m, uint32_t rank) {
  // one lane a page of every range (q[0..H-1], s[0..H-1]), the loader's order; a table read from the drive pins no q
  const Q4PleTable& t = m.ple;
  const uint32_t heads = uint32_t(t.s.size()), ranges = 2 * heads;
  std::vector<uint32_t> first(ranges + 1, 0);
  for (uint32_t r = 0; r < ranges; ++r) {
    const l0::Mem* const at = r < heads ? (t.q.empty() ? nullptr : t.q[r].get()) : t.s[r - heads].get();
    uint32_t pages = 0;
    while (at && uint64_t(pages) * kQ4PlePage + 8 <= at->size()) ++pages;
    first[r + 1] = first[r] + pages;
  }
  const uint32_t pages = first[ranges];
  if (pages != t.page_words.size())
    throw std::runtime_error(std::format("the n-gram table records {} page words for {} pages", t.page_words.size(), pages));
  l0::Mem at(ctx, l0::MemKind::Device, first.size() * 4), out(ctx, l0::MemKind::Device, size_t(pages) * 8 + 8);
  l0::CmdList now = l0::CmdList::immediate(ctx);
  now.copy(at.ptr(), first.data(), first.size() * 4);
  l0::Module module(ctx, kernels::path(kernels::embedding::ple_check_variant(t.scale == Q4PleScale::Bf16, kernels::shapes(m.desc))));
  l0::Kernel k = module.kernel("embedding_ngram_step_check");
  k.group_size(kernels::embedding::kPleCheckWg);
  k.indirect_host();   // the ranges are reached through the table of their addresses
  k.arg_ptr(0, rank ? m.ple_ptrs1->ptr() : t.ptrs->ptr());
  k.arg_ptr(1, at.ptr());
  k.arg_ptr(2, out.ptr());
  k.arg<uint32_t>(3, pages);
  now.launch(k, (pages + kernels::embedding::kPleCheckWg - 1) / kernels::embedding::kPleCheckWg);
  std::vector<uint64_t> got(pages);
  now.copy(got.data(), out.ptr(), size_t(pages) * 8);
  for (uint32_t g = 0; g < pages; ++g)
    if (got[g] != t.page_words[g]) {
      uint32_t r = 0;
      while (first[r + 1] <= g) ++r;
      throw std::runtime_error(std::format(
          "card {} reads page {} of the n-gram table's {} {} as a different word than the loader wrote: a pinned host page "
          "is aliased or unmapped. Load again; if it repeats, report it with this line",
          rank, g - first[r], r < heads ? "rows" : "scales", r % heads));
    }
}

void check_experts(l0::Context& ctx, const Q4LoadedModel& m, uint32_t rank) {
  const Q4DevicePart& p = m.parts[rank];
  const uint32_t n = uint32_t(p.check_words.size()), experts = m.desc.experts;
  if (n == 0 || p.check_idx.size() != n || p.check_off.size() != n || !p.expert_table)
    throw std::logic_error(std::format("card {} holds an experts' table and no words to check it by", rank));
  l0::Mem idx(ctx, l0::MemKind::Device, size_t(n) * 4), off(ctx, l0::MemKind::Device, size_t(n) * 4),
      out(ctx, l0::MemKind::Device, size_t(n) * 8);
  l0::CmdList now = l0::CmdList::immediate(ctx);
  now.copy(idx.ptr(), p.check_idx.data(), size_t(n) * 4);
  now.copy(off.ptr(), p.check_off.data(), size_t(n) * 4);
  l0::Module module(ctx, kernels::path(kernels::experts::expert_check_variant()));
  l0::Kernel k = module.kernel("experts_load_check");
  k.group_size(kernels::experts::kExpertCheckWg);
  k.indirect_host();   // the host's experts are reached through the table, as the step's launches reach them
  k.arg_ptr(0, p.expert_table->ptr());
  k.arg_ptr(1, idx.ptr());
  k.arg_ptr(2, off.ptr());
  k.arg_ptr(3, out.ptr());
  k.arg<uint32_t>(4, n);
  now.launch(k, (n + kernels::experts::kExpertCheckWg - 1) / kernels::experts::kExpertCheckWg);
  std::vector<uint64_t> got(n);
  now.copy(got.data(), out.ptr(), size_t(n) * 8);
  for (uint32_t g = 0; g < n; ++g)
    if (got[g] != p.check_words[g]) {
      const uint32_t l = p.check_idx[g] / (2 * experts), e = p.check_idx[g] % (2 * experts);
      const mqb::experts::Tier& tier = rank ? m.tier1 : m.tier;
      throw std::runtime_error(std::format(
          "card {} reads layer {}'s expert {} ({} block, in {} memory) at byte {} as a different word than the "
          "checkpoint's: the upload or its address in the table is wrong, or a pinned page is aliased or unmapped. Load "
          "again; if it repeats, report it with this line",
          rank, l, e % experts, e < experts ? "gate and up" : "down", tier.resident(l, e % experts) ? "card" : "host",
          p.check_off[g]));
    }
}
}  // namespace

void check_load(l0::Context& ctx, const Q4LoadedModel& m, uint32_t rank) {
  if (m.desc.has_ple()) check_pages(ctx, m, rank);
  const char* const off = std::getenv("B70_Q4_EXPERT_CHECK");
  if (!m.desc.dense() && !(off && std::string_view(off) == "off")) check_experts(ctx, m, rank);
}

void check_built(const Model& m, const Q4LoadedModel& loaded, uint32_t rank) {
  const Qwen4ExpDesc& one = loaded.desc;
  const bool split = m.cards > 1, head = m.head && rank + 1 == m.cards, bf16_scales = loaded.ple.scale == Q4PleScale::Bf16;
  const bool table = loaded.parts[rank].layers[0].expert_row != nullptr;
  const Qwen4ExpDesc card = split ? q4_tp_card(one, rank) : one;
  const kernels::ShapeSet& sh = kernels::shapes(one);
  std::vector<std::pair<std::string_view, std::vector<std::string>>> asked;   // by the setting or list that asks
  const auto add = [&](std::string_view by, std::vector<std::string> v) {
    asked.emplace_back(by, kernels::kv8_variants(std::move(v), one.kv8));
  };
  const std::string_view decode = split ? "the decode lists on the cards" : "the decode lists";
  // a request's own steps; a list of several requests is in the table only where its builds are there (lists.cc)
  for (const ListForm& f : m.lists.forms) {
    const bool wide = f.form == Form::Wide;
    if (!wide && f.form != Form::First && f.form != Form::Rows) continue;
    if (split)
      add(decode, wide ? kernels::tp_wide_variants(card, rank, table, f.rows, sh) : kernels::tp_decode_variants(one, rank, table, f.rows, true));
    else
      asked.emplace_back(decode, wide ? kernels::wide_variants(one, true, bf16_scales, f.rows, head)
                                      : kernels::verify_variants(one, f.rows, true, bf16_scales));
    if (head) asked.push_back({"the drafting head", {kernels::drafter::mtp_variant(f.rows, false, sh)}});
  }
  if (head) add("the drafting head", kernels::draft_variants(true, sh));
  if (m.head) asked.push_back({"the drafting head", {kernels::drafter::draft_prob_variant(card.vocab, card.vocab_used)}});
  if (m.taps && rank == 0)
    asked.push_back({"the drafter's taps", {kernels::drafter::tap_mean_variant(sh, kernels::drafter::taps_at_read(sh) ? 1 : 0)}});
  if (pages_of(one.seqs) == Pages::Table)
    for (auto& [by, names] : asked) names.append_range(kernels::paged_twins(names, sh));
  // the prompt pass
  for (const uint32_t rows : {kPfC, std::min(loaded.pf_rows, kPfCWide), loaded.pf_rows}) {
    add("the prompt pass", split ? kernels::tp_prefill_variants(one, bf16_scales, rows) : kernels::prefill_variants(one, bf16_scales, rows));
    if (head) add("the prompt pass beside the drafting head", kernels::mtp_prefill_variants(rows, sh));
  }
  if (one.pf_int8) asked.emplace_back("the int8 prompt pass", kernels::pf_int8_variants(card, sh));
  if (pages_of(one.seqs) == Pages::Table) asked.emplace_back("the K/V pages of several requests", kernels::pool_variants(one.kv8, split, head, false, sh));
  for (auto& [by, names] : asked)
    for (const std::string& n : kernels::experts::x8_variants(std::move(names), one.forms.int8()))
      mqb::blocks::KernelSet::require(n, std::format("{} of {}", by, q4_model_name(one)));
}

}  // namespace model::qwen4
