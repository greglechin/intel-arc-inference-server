// Host only: --resid-dump's files (cli/resid_dump.h). The .npy writer's bytes as NumPy reads them (format 1.0: the
// magic, the header dict ending in '\n' at a multiple of 64 bytes, the data after it), the request object's refusals
// and default layers, and one tapped pass's three files from a synthetic row buffer: the residual rows, the final
// rows and the sidecar's positions and token ids.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "check.h"
#include "cli/resid_dump.h"

namespace {

using ojson = nlohmann::ordered_json;

std::string slurp(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), {}};
}

// (header dict, data) of a .npy file, its framing checked
std::pair<std::string, std::string> npy(const std::string& path) {
  const std::string f = slurp(path);
  CHECK(f.size() >= 10 && f.compare(0, 6, "\x93NUMPY") == 0 && f[6] == 1 && f[7] == 0);
  const size_t len = uint8_t(f[8]) | size_t(uint8_t(f[9])) << 8;
  CHECK_EQ((10 + len) % 64, size_t(0));
  CHECK_EQ(f[10 + len - 1], '\n');
  return {f.substr(10, len), f.substr(10 + len)};
}

void refused(const ojson& field, const std::string& part) {
  try {
    cli::parse_resid_request(field, 40);
  } catch (const std::invalid_argument& e) {
    if (std::string(e.what()).find(part) == std::string::npos) {
      std::fprintf(stderr, "refusal '%s' does not name '%s'\n", e.what(), part.c_str());
      std::exit(1);
    }
    return;
  }
  std::fprintf(stderr, "%s was not refused\n", field.dump().c_str());
  std::exit(1);
}

}  // namespace

int main() {
  const std::filesystem::path dir = std::filesystem::temp_directory_path() / "resid_dump_test";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);

  // the writer: a 3-D and a 1-D shape
  const std::vector<uint16_t> v = {1, 2, 3, 4, 5, 6, 0xFFFF, 0x3F80, 0, 7, 8, 9};
  cli::write_npy_u16((dir / "a.npy").string(), {2, 3, 2}, v.data(), v.size() * 2);
  auto [head, data] = npy((dir / "a.npy").string());
  CHECK(head.starts_with("{'descr': '<u2', 'fortran_order': False, 'shape': (2, 3, 2), }"));
  CHECK_EQ(data.size(), v.size() * 2);
  CHECK(std::memcmp(data.data(), v.data(), data.size()) == 0);
  cli::write_npy_u16((dir / "b.npy").string(), {5}, v.data(), 10);
  CHECK(npy((dir / "b.npy").string()).first.starts_with("{'descr': '<u2', 'fortran_order': False, 'shape': (5,), }"));
  CHECK(!std::filesystem::exists(dir / "b.npy.tmp"));

  // the request object
  const cli::ResidRequest d = cli::parse_resid_request(ojson{{"name", "run-1"}, {"from", 7}}, 40);
  CHECK((d.layers == std::vector<uint32_t>{0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 39, 40}));
  CHECK_EQ(d.stride, 1u);
  CHECK_EQ(d.from, 7u);
  refused(ojson::array(), "expects an object");
  refused(ojson{{"from", 1}}, "name");
  refused(ojson{{"name", "../x"}, {"from", 1}}, "[A-Za-z0-9._-]");
  refused(ojson{{"name", "x"}}, "from");
  refused(ojson{{"name", "x"}, {"from", -1}}, "from must be a whole number");
  refused(ojson{{"name", "x"}, {"from", 1}, {"stride", 0}}, "stride 0");
  refused(ojson{{"name", "x"}, {"from", 1}, {"layers", {4, 0}}}, "ascending");
  refused(ojson{{"name", "x"}, {"from", 1}, {"layers", {41}}}, "indices 0..40");
  refused(ojson{{"name", "x"}, {"from", 1}, {"labels", 3}}, "labels");
  refused(ojson{{"name", "x"}, {"from", 1}, {"layer", {1}}}, "unknown key \"layer\"");

  // one pass: 2 layers, positions 3, 5, 7 of a 9-id prompt, hc 2 x hidden 4
  const cli::ResidRequest r = cli::parse_resid_request(
      ojson{{"name", "stuck-seed26"}, {"from", 3}, {"stride", 2}, {"layers", {1, 40}}, {"labels", {{"stuck", true}}}},
      40);
  const uint32_t n = 3, hc = 2, hidden = 4;
  std::vector<uint16_t> rows(2 * n * hc * hidden + n * hidden);
  for (size_t i = 0; i < rows.size(); ++i) rows[i] = uint16_t(i);
  const std::vector<uint32_t> ids = {10, 11, 12, 13, 14, 15, 16, 17, 18};
  const ojson reply = cli::write_resid_files(dir.string(), r, ids, n, 40, hc, hidden, rows.data(), "m", "b");
  CHECK_EQ(reply.at("positions").get<uint32_t>(), n);
  CHECK_EQ(reply.at("bytes").get<size_t>(), rows.size() * 2);
  const auto [rh, rd] = npy((dir / "stuck-seed26.resid.npy").string());
  CHECK(rh.find("'shape': (2, 3, 2, 4)") != std::string::npos);
  CHECK(std::memcmp(rd.data(), rows.data(), rd.size()) == 0 && rd.size() == 2 * n * hc * hidden * 2);
  const auto [fh, fd] = npy((dir / "stuck-seed26.final.npy").string());
  CHECK(fh.find("'shape': (3, 4)") != std::string::npos);
  CHECK(std::memcmp(fd.data(), rows.data() + 2 * n * hc * hidden, fd.size()) == 0 && fd.size() == n * hidden * 2);
  const nlohmann::json side = nlohmann::json::parse(slurp((dir / "stuck-seed26.json").string()));
  CHECK((side.at("ids").get<std::vector<uint32_t>>() == std::vector<uint32_t>{13, 15, 17}));
  CHECK_EQ(side.at("prompt_tokens").get<size_t>(), ids.size());
  CHECK_EQ(side.at("model_layers").get<uint32_t>(), 40u);
  CHECK(side.at("labels").at("stuck").get<bool>());
  CHECK((side.at("files").at("resid").at("shape").get<std::vector<uint32_t>>() == std::vector<uint32_t>{2, 3, 2, 4}));
  std::filesystem::remove_all(dir);
  std::puts("resid_dump_test: ok");
  return 0;
}
