#pragma once
// The snapshot identity shared by the server fingerprint and the vision sidecar handshake. This is
// deliberately a header: the daemon's protocol target must not link the HTTP server library.
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "mqb/loader/snapshot_layout.h"
#include "server/sha256.h"

namespace server {

// A hex sha256 over the snapshot's config file and its weights index, named by its layout (mqb/loader/snapshot_layout.h:
// config.json, model.safetensors.index.json), else each *.safetensors file's name and size, file names sorted. Empty
// when there is no config file.
inline std::string snapshot_export_digest(const std::string& snapshot) {
  namespace fs = std::filesystem;
  const auto read = [](const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), {});
  };
  const fs::path dir(snapshot);
  const mqb::loader::SnapshotLayout& layout = mqb::loader::layout_of(snapshot);
  if (!fs::is_regular_file(dir / layout.config)) return "";
  std::string bytes = std::string(layout.config) + "\n" + read(dir / layout.config);
  if (fs::is_regular_file(dir / layout.index)) {
    bytes += std::string(layout.index) + "\n" + read(dir / layout.index);
  } else {
    std::vector<std::string> files;
    for (const auto& e : fs::directory_iterator(dir))
      if (e.path().extension() == ".safetensors")
        files.push_back(e.path().filename().string() + " " + std::to_string(fs::file_size(e.path())));
    std::sort(files.begin(), files.end());
    for (const std::string& f : files) bytes += f + "\n";
  }
  return sha256_hex(bytes.data(), bytes.size());
}

}  // namespace server
