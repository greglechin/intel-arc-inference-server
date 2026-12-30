#pragma once
// b70-serve's start for a model of the registry (model/registry.h): the flags and the checkpoint read, the cards
// opened, the copies of the model planned and loaded, the server over them. It names no model.
#include <cstdint>
#include <string>
#include <vector>

#include "cli/max_len.h"
#include "cli/serve_flag_table.h"
#include "cli/serve_flags.h"
#include "server/server.h"

namespace mqb::serve {

// The listener that answers while the model loads (GET /health 503); the server takes its port over.
extern server::LoadingListener* g_loading;

// What run() settled before a model's start is asked: the flags, the options every model serves with and the values
// read from the flags for all of them.
struct Start {
  const cli::serve::Flags& f;
  const std::string& path;        // the model argument as given
  server::Options& options;
  cli::MaxLenArg max_len{};       // --max-len
  size_t reserve = 0;             // the device memory every plan leaves free
  bool prefix_auto = true;        // --prefix-cache-gb auto
  uint32_t prefix_cache_gb = 0;   // --prefix-cache-gb N
};

// The start: the refusals that need no card first, then the cards, every copy's plan, every copy's load, the image
// tower, the prefix cache from the host memory that is left, the server. Returns the process's exit code.
int serve(Start& s);

// The ids that end an answer: the snapshot's generation_config.json's; without that file those of the release the
// model's settings state (`model`).
std::vector<uint32_t> eos_ids(const std::string& snapshot_dir, const mqb::chat::Sampling& model);

// The sampling defaults: the snapshot's generation_config.json's (greedy when the file does not ask to sample) or, as
// above, the release's, then
// --override-generation-config's fields over them (vLLM's order). A request's own fields win; "temperature": 0 is
// greedy. Printed at the start.
server::Sampling generation_defaults(const std::string& snapshot_dir, const mqb::chat::Sampling& model,
                                     const cli::serve::Flags& f);

// Listens until a stop signal or a lost card ends the server; returns the process's exit code.
int listen_until_stopped(server::Server& server, const server::Options& options);

}  // namespace mqb::serve
