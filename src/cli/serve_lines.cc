// The lines of a start (cli/serve_lines.h).
#include "cli/serve_lines.h"

#include <algorithm>
#include <format>

#include <nlohmann/json.hpp>

#include "common/enum_reflect.h"
#include "mqb/mnemosyne/kv_form.h"

namespace cli::serve {

std::string eos_text(const std::vector<uint32_t>& ids) {
  std::string text = "[";
  for (size_t i = 0; i < ids.size(); ++i) {
    if (i != 0) text += ", ";
    text += std::to_string(ids[i]);
  }
  return text + "]";
}

std::string pool_line(const Started& st, uint32_t c, const std::string& tag) {
  const Pool& p = st.pools.at(c);
  const uint64_t positions = uint64_t(p.ceiling) * mqb::mnemosyne::kKvPage;
  // one request's last page ends at its cap
  const uint64_t tokens = p.requests == 1 ? std::min<uint64_t>(positions, p.one_request) : positions;
  return std::format("kv pool{}: {:d} pages of {:d} ({:d} tokens) shared by {:d} request{}; one request up to {:d}{}{}{}",
                     tag, p.ceiling, mqb::mnemosyne::kKvPage, tokens, p.requests, p.requests == 1 ? "" : "s", p.one_request,
                     p.one_request < p.asked
                         ? std::format(" (not the {:d} {}: the cards and host memory hold no more pages)", p.asked,
                                       st.max_len_given ? "of --max-len" : "the model was trained on")
                         : "",
                     st.max_len_given && p.one_request >= p.asked ? " (--max-len)" : "",
                     p.ceiling == p.pages
                         ? std::string()
                         : std::format("; {:d} pages from the start, growing by {:d}", p.pages, p.step));
}

std::vector<std::string> drafter_lines(const model::Settings& model, std::string_view asked, std::string_view spec,
                                       std::string_view kind, uint32_t k, std::string_view why,
                                       const drafter_origin::Origin& origin) {
  std::string line = std::format("spec: {}{}", asked == "auto" ? "auto -> " : "", spec);
  if (!kind.empty()) line += std::format(" - {}, up to {:d} drafts a request a round", kind, k);
  std::string about(why);
  if (const std::string from = drafter_origin::describe(origin); !from.empty())
    about += about.empty() ? from.substr(2) : from;   // `from` starts with ", "
  if (!about.empty()) line += " (" + about + ")";
  std::vector<std::string> lines{line};
  if (std::string newer = drafter_origin::warning(model, origin); !newer.empty()) lines.push_back(std::move(newer));
  return lines;
}

std::string max_len_line(const std::string& tag, uint32_t max_len, size_t reserve, uint32_t trained) {
  return std::format("max_len{}: auto -> {:d} (the most a request reaches in the memory beside a {:.3f} GB reserve on each "
                     "card; trained context {:d})", tag, max_len, reserve / 1e9, trained);
}

std::string chunk_line(bool asked, uint32_t planned, uint32_t rows) {
  return std::format("prefill chunk: {:d} rows ({})", rows,
                     asked ? "--prefill-chunk"
                     : planned != 0 ? "auto: the width the memory beside the context takes"
                                    : "auto: the model's own");
}

mqb::serve::VramCard card_chart(const CardParts& parts) {
  return {.used = {{"weights", parts.weights}, {"KV cache", parts.kv}, {"decode state", parts.state},
                   {"drafter", parts.drafter}, {"prefill scratch", parts.scratch}, {"tower", parts.tower}},
          .reserve = parts.reserve, .total = parts.total};
}

std::string host_line(size_t weights, uint64_t available) {
  return std::format("weights in host memory: {:.1f} GB ({:.1f} GB of it were available before the load)", weights / 1e9,
                     double(available) / 1e9);
}

std::string host_lock_line(size_t locked, size_t plain, size_t limit) {
  if (locked + plain == 0)
    return "host memory: nothing to lock (no weights are kept there and the prefix cache is off)";
  const std::string line = std::format("host memory: {:.1f} GB locked against swap", locked / 1e9);
  if (plain == 0) return line;
  return line + std::format(", {:.1f} GB not and may be swapped out: ", plain / 1e9) +
         (locked + plain > limit
              ? std::format("the memlock limit (ulimit -l) is {:d} KiB. Raise it to unlimited: --ulimit memlock=-1 in "
                            "Docker, LimitMEMLOCK=infinity in a systemd unit, memlock in /etc/security/limits.conf for "
                            "a login", limit >> 10)
              : std::string("the system or the graphics driver refused to lock it"));
}

std::string mode_text(const Started& st) {
  std::string mode = "1 card";
  if (st.mode == cli::Parallel::Tp) mode = "tp - every layer split over 2 cards";
  if (st.mode == cli::Parallel::Replica) mode = "replica - the model on each of 2 cards";
  if (st.mode == cli::Parallel::ReplicaTp) mode = std::format("replica-tp - {:d} pairs of cards, each tp", st.pools.size());
  if (st.requests > 1) mode += std::format(", {:d} requests at once", st.requests);
  return mode;
}

std::string started_json(const Started& st) {
  nlohmann::json pools = nlohmann::json::array();
  for (const Pool& p : st.pools)
    pools.push_back({{"requests", p.requests}, {"pages", p.pages}, {"ceiling", p.ceiling}, {"step", p.step},
                     {"one_request", p.one_request}});
  return nlohmann::json{{"model", st.model},       {"writes", st.writes},           {"chat_format", st.chat_format}, {"mode", common::enum_name(st.mode)},
                        {"requests", st.requests}, {"pools", pools},                {"eos", st.eos},
                        {"prefill", st.prefill},   {"prefill_chunk", st.chunk},
                        {"spec", st.spec},         {"spec_max", st.spec_k},         {"kv_cache", st.kv},
                        {"deterministic", st.deterministic},                        {"vision", st.vision}}
      .dump();
}

std::string listening_line(const Started& st) {
  std::string cap = std::to_string(st.pools.at(0).one_request);   // the copies' caps where they differ
  if (std::ranges::any_of(st.pools, [&](const Pool& p) { return p.one_request != st.pools[0].one_request; })) {
    cap.clear();
    for (const Pool& p : st.pools) cap += (cap.empty() ? "" : " / ") + std::to_string(p.one_request);
  }
  if (!st.writes)
    return std::format("{}, {}, a run of a request up to {} tokens, prefill {} (calls of up to {:d})", st.model,
                       mode_text(st), cap, st.prefill, st.chunk);
  std::string spec = st.spec;
  if (st.spec != "off") spec += " " + std::to_string(st.spec_k);
  if (!st.drafter.empty()) spec += " (" + st.drafter + ")";
  return std::format("{} ({} chat format), {}, one request up to {}, eos {}, prefill {} (calls of up to {:d}), spec {}, "
                     "kv cache {}{}{}", st.model, st.chat_format, mode_text(st), cap, eos_text(st.eos), st.prefill,
                     st.chunk, spec, st.kv, st.deterministic ? ", deterministic" : "", st.vision ? ", vision on" : "");
}

}  // namespace cli::serve
