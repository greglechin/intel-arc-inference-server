#pragma once
// b70-serve --resid-dump DIR: the residual-stream study's server (one card, --spec off, --prefix-cache-gb 0, --vision
// off, one request at a time; tools/interp/README.md). A /v1/completions request from this machine, not streamed,
// whose body carries
//   "resid_dump": {"name": "stuck-seed26", "from": 81234, "stride": 4, "layers": [0, 4, 8, 40], "labels": {...}}
// has its prompt pass tapped (runtime::qwen4exp::Qwen4ExpEngine::set_resid_tap) at the positions from, from + stride,
// ... below the prompt's end, and three files written to DIR:
//   <name>.resid.npy   uint16 [layers][n][hc][hidden], bfloat16 bit patterns: the residual stream each named layer
//                      reads - all hc hyper-connection streams of the row, each the embedding plus every block before
//                      it added with that block's inject weight for the stream - and for layer index desc.layers the
//                      last layer's output (what the final mixer reads)
//   <name>.final.npy   uint16 [n][hidden], bfloat16: the final mixer's output, the row lm_head reads
//   <name>.json        the sidecar: model, build, layers, from / stride / n, the shapes and dtype, the prompt's length,
//                      the dumped positions' token ids and `labels` as sent
// `layers` defaults to every 4th layer, the last and its output; `stride` to 1.
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <print>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace cli {

// NumPy's .npy format 1.0 holding `data` as uint16 ("<u2") of `shape` in C order: the magic, the header dict padded
// with spaces to end at a multiple of 64 bytes with '\n', then the bytes. Written to path + ".tmp", then renamed.
inline void write_npy_u16(const std::string& path, const std::vector<uint64_t>& shape, const void* data, size_t bytes) {
  std::string dims;
  for (uint64_t d : shape) dims += (dims.empty() ? "" : ", ") + std::to_string(d);
  if (shape.size() == 1) dims += ",";
  std::string header = "{'descr': '<u2', 'fortran_order': False, 'shape': (" + dims + "), }";
  while ((10 + header.size() + 1) % 64) header += ' ';
  header += '\n';
  const std::string tmp = path + ".tmp";
  {
    std::ofstream out(tmp, std::ios::binary);
    const char magic[8] = {'\x93', 'N', 'U', 'M', 'P', 'Y', 1, 0};
    const uint16_t length = uint16_t(header.size());
    out.write(magic, 8);
    out.write(reinterpret_cast<const char*>(&length), 2);
    out.write(header.data(), std::streamsize(header.size()));
    out.write(static_cast<const char*>(data), std::streamsize(bytes));
    if (!out) throw std::runtime_error("cannot write " + tmp + " (is the --resid-dump directory full or read-only?)");
  }
  std::filesystem::rename(tmp, path);
}

struct ResidRequest {
  std::string name;
  uint32_t from = 0, stride = 1;
  std::vector<uint32_t> layers;   // ascending, at most the model's layer count (its output)
  nlohmann::ordered_json labels = nlohmann::ordered_json::object();
};

// The request's "resid_dump" object over a model of `layers` layers. Throws std::invalid_argument naming the key.
inline ResidRequest parse_resid_request(const nlohmann::ordered_json& f, uint32_t layers) {
  const auto bad = [](const std::string& what) { throw std::invalid_argument("resid_dump: " + what); };
  if (!f.is_object()) bad("expects an object {\"name\", \"from\", \"stride\", \"layers\", \"labels\"}");
  for (const auto& [key, value] : f.items())
    if (key != "name" && key != "from" && key != "stride" && key != "layers" && key != "labels")
      bad("unknown key \"" + key + "\" (name, from, stride, layers, labels)");
  ResidRequest r;
  if (!f.contains("name") || !f.at("name").is_string()) bad("name (the files' stem) is required");
  r.name = f.at("name").get<std::string>();
  const char* allowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-";
  if (r.name.empty() || r.name.size() > 200 || r.name.front() == '.' ||
      r.name.find_first_not_of(allowed) != std::string::npos)
    bad("name \"" + r.name + "\" must be 1-200 of [A-Za-z0-9._-], not starting with '.'");
  const auto count = [&](const char* key, uint64_t most) {
    const nlohmann::ordered_json& v = f.at(key);
    if (!v.is_number_integer() || v.get<int64_t>() < 0 || v.get<uint64_t>() > most)
      bad(std::string(key) + " must be a whole number up to " + std::to_string(most));
    return uint32_t(v.get<uint64_t>());
  };
  if (!f.contains("from")) bad("from (the first prompt position dumped) is required");
  r.from = count("from", UINT32_MAX);
  if (f.contains("stride")) r.stride = count("stride", 1u << 16);
  if (r.stride == 0) bad("stride 0 would dump one position forever: give 1 or more");
  if (f.contains("layers")) {
    if (!f.at("layers").is_array() || f.at("layers").empty()) bad("layers must be a non-empty array of layer indices");
    for (const nlohmann::ordered_json& l : f.at("layers")) {
      if (!l.is_number_integer() || l.get<int64_t>() < 0 || l.get<uint64_t>() > layers)
        bad("layers must hold indices 0.." + std::to_string(layers) + " (" + std::to_string(layers) +
            ": the last layer's output), got " + l.dump());
      r.layers.push_back(l.get<uint32_t>());
    }
    if (!std::ranges::is_sorted(r.layers) || std::ranges::adjacent_find(r.layers) != r.layers.end())
      bad("layers must be ascending without repeats");
  } else {
    for (uint32_t l = 0; l < layers; l += 4) r.layers.push_back(l);
    if (r.layers.back() != layers - 1) r.layers.push_back(layers - 1);
    r.layers.push_back(layers);
  }
  if (f.contains("labels")) {
    if (!f.at("labels").is_object()) bad("labels must be an object (copied into the sidecar)");
    r.labels = f.at("labels");
  }
  return r;
}

// The files of one tapped prompt pass into `dir`: `rows` holds [layers][n][hc][hidden] then [n][hidden] bf16 (the
// engine's ResidTap::rows), `ids` the prompt's ids, `model_layers` the model's layer count. Prints one line before
// writing; returns the reply's object.
inline nlohmann::ordered_json write_resid_files(const std::string& dir, const ResidRequest& r,
                                                const std::vector<uint32_t>& ids, uint32_t n, uint32_t model_layers,
                                                uint32_t hc, uint32_t hidden, const void* rows,
                                                const std::string& model, const std::string& build) {
  const uint64_t L = r.layers.size();
  const size_t resid_bytes = L * n * hc * hidden * 2, final_bytes = size_t(n) * hidden * 2;
  const std::string stem = (std::filesystem::path(dir) / r.name).string();
  std::print(stderr, "resid dump: {} - {:d} positions (from {:d}, stride {:d}) x {:d} layers, {:.3f} GB -> {}.*\n",
             r.name, n, r.from, r.stride, L, double(resid_bytes + final_bytes) / 1e9, stem);
  std::fflush(stderr);
  write_npy_u16(stem + ".resid.npy", {L, n, hc, hidden}, rows, resid_bytes);
  write_npy_u16(stem + ".final.npy", {n, hidden}, static_cast<const uint8_t*>(rows) + resid_bytes, final_bytes);
  std::vector<uint32_t> at;
  for (uint32_t k = 0; k < n; ++k) at.push_back(ids.at(size_t(r.from) + size_t(k) * r.stride));
  nlohmann::ordered_json side = {
      {"model", model},
      {"build", build},
      {"dtype", "bfloat16 (stored as uint16 bit patterns: float32 = uint32(u) << 16)"},
      {"layers", r.layers},
      {"model_layers", model_layers},
      {"layer_note", "layer l < model_layers: the residual stream (all hc streams) layer l reads before its norm; "
                     "l = model_layers: the last layer's output, which the final mixer reads"},
      {"from", r.from},
      {"stride", r.stride},
      {"n", n},
      {"prompt_tokens", ids.size()},
      {"hc", hc},
      {"hidden", hidden},
      {"files",
       {{"resid", {{"file", r.name + ".resid.npy"}, {"shape", {L, n, hc, hidden}}}},
        {"final", {{"file", r.name + ".final.npy"}, {"shape", {n, hidden}}}}}},
      {"ids", at},
      {"labels", r.labels}};
  {
    std::ofstream out(stem + ".json");
    out << side.dump(1) << '\n';
    if (!out) throw std::runtime_error("cannot write " + stem + ".json");
  }
  return {{"files", {r.name + ".resid.npy", r.name + ".final.npy", r.name + ".json"}},
          {"positions", n},
          {"bytes", resid_bytes + final_bytes}};
}

}  // namespace cli
