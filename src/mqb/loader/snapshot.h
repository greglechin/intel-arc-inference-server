#pragma once
#include <string>

#include "common/json.h"

namespace mqb::loader {
// Resolves a model argument to a snapshot directory (with trailing '/').
// Accepts an absolute/relative directory containing config.json (or params.json), or an HF
// repo id "<org>/<name>" resolved against the local cache
// ($HF_HOME or ~/.cache/huggingface, + /hub/models--<org>--<name>, revision
// from refs/main). Never downloads; throws naming the exact path on failure. `marker`: the file that makes the snapshot
// whole (an engine-only export without a config.json names its own); empty: its layout's (snapshot_layout.h).
std::string resolve_snapshot(const std::string& arg, const std::string& marker = "");

// A JSON file (a snapshot's config.json and the like) parsed whole; throws naming the path when it cannot be read.
common::json::Value read_json(const std::string& path);
}  // namespace mqb::loader
