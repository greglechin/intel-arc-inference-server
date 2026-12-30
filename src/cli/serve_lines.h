#pragma once
// What every model's start says: the pool line and the listening line, each one text filled from one struct, which
// GET /v1/status shows too.
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "cli/drafter_origin.h"
#include "cli/pipeline_args.h"   // cli::Parallel
#include "model/settings.h"
#include "mqb/serve/vram_bars.h"

namespace cli::serve {

// The EOS ids as the listening line says them: "[a, b]".
std::string eos_text(const std::vector<uint32_t>& ids);

// What a start says in its lines and GET /v1/status shows: filled once its copies stand.
struct Pool {   // a copy's K/V pages
  uint32_t requests = 1, pages = 0;
  uint32_t ceiling = 0;       // with what it may borrow
  uint32_t step = 0;          // ... so many pages at a time
  uint32_t one_request = 0;   // the positions one may reach
  uint32_t asked = 0;         // and those it was to: --max-len, or what the model was trained on
};
struct Started {
  std::string model{};                         // the model's name
  bool writes = true;                          // false: it hands rows of a prompt back, and has no pages and no drafts
  std::string chat_format{};
  cli::Parallel mode = cli::Parallel::One;
  uint32_t requests = 1;                     // at once, over every copy
  std::vector<Pool> pools{};                   // a copy each
  bool max_len_given = false;                // --max-len N capped a request
  std::vector<uint32_t> eos{};
  std::string prefill{};                       // the prompt pass: "l0", "l0-int8"
  uint32_t chunk = 0;                        // its rows a chunk
  std::string spec = "off";                  // off, mtp, dflash
  uint32_t spec_k = 0;                       // the most drafts a step
  std::string drafter{};                       // what drafts and where ("the head whole on card 1"); empty: nothing to add
  std::string kv{};                            // the KV cache's format
  bool deterministic = false, vision = false;
};
// The pool line of copy `c`, named `tag`, and the listening line's part behind the address.
std::string pool_line(const Started& st, uint32_t c, const std::string& tag);
std::string listening_line(const Started& st);
// Where MqbServed::trees_missing: the setting is on and changes nothing.
inline constexpr std::string_view kTreesMissing =
    "spec: draft trees are on in the model's settings, but this build has no kernels that verify them here: a request's "
    "drafts are verified as one chain";
// How the model sits on the cards and its requests at once (server::Options::parallel_desc; the listening line's part).
std::string mode_text(const Started& st);
// The lines of what a start chose by itself.
// The drafter: `asked` is --spec as given, `spec` what runs (off, mtp, dflash), `kind` the drafter's name (empty: none)
// with its most drafts `k`, `why` what it was chosen for, `origin` the release a drafter with a checkpoint of its own
// was made from. A second line names what replaces an outdated one (the model's settings).
std::vector<std::string> drafter_lines(const model::Settings& model, std::string_view asked, std::string_view spec,
                                       std::string_view kind, uint32_t k, std::string_view why,
                                       const drafter_origin::Origin& origin);
// --max-len auto's length on copy `tag`: the most positions a request reaches, `reserve` bytes of each card kept free.
std::string max_len_line(const std::string& tag, uint32_t max_len, size_t reserve, uint32_t trained);
// The prompt pass's chunk: `asked` --prefill-chunk was given, `planned` the width the start planned scratch for (0: the
// model's own), `rows` what a call takes.
std::string chunk_line(bool asked, uint32_t planned, uint32_t rows);
// A card's memory as the plan has it: the share's parts, the drafter's, a tower's, the bytes kept free, the card's all.
struct CardParts {
  size_t weights = 0, kv = 0, state = 0, scratch = 0, drafter = 0, tower = 0, reserve = 0, total = 0;
};
mqb::serve::VramCard card_chart(const CardParts& parts);
// Weights the plan leaves in host memory, and what the machine had free before the load.
std::string host_line(size_t weights, uint64_t available);
// --lock-host-memory: the bytes of the big host buffers that are locked against swap, those that are not, and why
// (`limit`: the memlock limit, SIZE_MAX: none).
std::string host_lock_line(size_t locked, size_t plain, size_t limit);
// The struct as GET /v1/status shows it (server::Options::started).
std::string started_json(const Started& st);

}  // namespace cli::serve
