#include "server/update_check.h"

#include <array>
#include <charconv>
#include <cstdio>
#include <filesystem>
#include <format>
#include <optional>
#include <print>
#include <system_error>
#include <thread>

#include <httplib.h>
#include <nlohmann/json.hpp>
#include <openssl/ssl.h>
#include <openssl/x509.h>

namespace server {

namespace {

// "X.Y.Z" (digits only) as numbers; anything else (a development version such as 1.4.2-dirty) is nullopt.
std::optional<std::array<unsigned, 3>> parse_version(std::string_view s) {
  std::array<unsigned, 3> v{};
  const char* p = s.data();
  const char* end = s.data() + s.size();
  for (size_t i = 0; i < v.size(); ++i) {
    if (i != 0) {
      if (p == end || *p != '.') return std::nullopt;
      ++p;
    }
    const auto [next, ec] = std::from_chars(p, end, v[i]);
    if (ec != std::errc{} || next == p) return std::nullopt;
    p = next;
  }
  if (p != end) return std::nullopt;
  return v;
}

}  // namespace

std::string update_line(std::string_view version, std::string_view tag) {
  if (!tag.starts_with('v')) return {};
  const std::string_view next = tag.substr(1);
  const auto current = parse_version(version), latest = parse_version(next);
  if (!current || !latest || *latest <= *current) return {};
  return std::format("b70-serve {} is available (this is {}): docker pull urakozz/intel-arc-inference-server:{} or "
                     "https://github.com/urakozz/intel-arc-inference-server/releases/latest\n",
                     next, version, next);
}

void start_update_check() {
  // No OpenSSL cleanup at exit: a server stopped while the request is still in flight must not free what it uses.
  OPENSSL_init_ssl(OPENSSL_INIT_NO_ATEXIT, nullptr);
  auto check = [] {
    try {
      // The system's CA store (the one its OpenSSL was built to read); without one there is nothing to verify with.
      std::error_code ec;
      if (!std::filesystem::exists(X509_get_default_cert_file(), ec) &&
          !std::filesystem::is_directory(X509_get_default_cert_dir(), ec))
        return;
      httplib::Client client("https://api.github.com");
      client.enable_server_certificate_verification(true);
      client.set_connection_timeout(5, 0);
      client.set_read_timeout(5, 0);
      const httplib::Result result = client.Get("/repos/urakozz/intel-arc-inference-server/releases/latest",
                                                httplib::Headers{{"User-Agent", "b70-serve/" B70_VERSION}});
      if (!result || result->status != 200) return;
      const nlohmann::json release = nlohmann::json::parse(result->body, nullptr, false);
      if (!release.is_object() || !release.contains("tag_name") || !release["tag_name"].is_string()) return;
      const std::string line = update_line(B70_VERSION, release["tag_name"].get<std::string>());
      if (!line.empty()) std::print(stderr, "{}", line);
    } catch (...) {
    }
  };
  try {
    std::thread(check).detach();
  } catch (const std::system_error&) {   // no thread to start: no check
  }
}

}  // namespace server
