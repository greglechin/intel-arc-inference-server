#pragma once
// A file through the client of a daemon that holds the small test family's tower (b70_visiond_small), or of a peer a test
// plays itself: the header read and the key made as a server's own flow does, the rows as they come back.
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "model/small_family/small_kernels.h"
#include "model/small_family/small_media.h"
#include "mqb/media_tower/engine.h"
#include "mqb/media_tower/remote/client.h"
#include "mqb/media_tower/remote/protocol.h"
#include "server/sha256.h"

namespace remote = mqb::media_tower::remote;

struct Encoded {
  mqb::media_tower::Digest digest{};
  std::vector<uint16_t> rows;
  bool kept = false;   // by the daemon: no preparation, no run
  double prepare_s = 0;
};

inline mqb::media_tower::Probed probe(const std::string& text) {
  struct Nowhere final : mqb::media_tower::Elsewhere {
    Made encode(const mqb::media_tower::File&, const mqb::media_tower::Probed&, std::span<uint16_t>) override { throw std::logic_error("not asked"); }
  };
  static Nowhere nowhere;
  static const small::SmallUnits units;
  static const mqb::media_tower::Engine::Seat seat{.units = &units, .elsewhere = &nowhere};
  static mqb::media_tower::Engine flow({&seat, 1});
  return flow.probe(small::file_of(text));
}
inline Encoded encode(remote::Client& client, const std::string& text) {
  const mqb::media_tower::Probed p = probe(text);
  Encoded e;
  e.rows.resize(size_t(p.grid.rows()) * small::kTapHidden);
  const mqb::media_tower::Elsewhere::Made made = client.encode(small::file_of(text), p, e.rows);
  e.digest = made.digest;
  e.prepare_s = made.prepare_s;
  e.kept = made.prepare_s == 0 && made.tower_s == 0;
  return e;
}
// The rows the small family's tower makes of a text.
inline std::vector<uint16_t> tower_rows(const std::string& text) {
  std::vector<uint16_t> rows;
  for (const uint32_t id : small::tower_ids(text)) {
    const uint32_t word = small::embed(id);
    rows.push_back(uint16_t(word)), rows.push_back(uint16_t(word >> 16));
  }
  return rows;
}

// What a peer played by a test answers a file with: rows of one value, the digest of the bytes.
inline std::vector<uint16_t> peer_rows(size_t bytes) { return std::vector<uint16_t>((bytes + 7) / 8 * small::kTapHidden, 0x3f80); }
inline nlohmann::json peer_answer(const remote::Frame& body) {
  return {{"digest", server::sha256_hex(body.payload.data(), body.payload.size())},
          {"grid", {1, 1, (body.payload.size() + 7) / 8}},
          {"width", small::kTapHidden},
          {"prepare_s", 0.5},
          {"tower_s", 0.25}};
}
inline void send_rows(remote::Connection& conn, const remote::Frame& body) {
  conn.send_json(remote::kEncodeRes, body.seq, peer_answer(body));
  const std::vector<uint16_t> rows = peer_rows(body.payload.size());
  conn.send(remote::kBodyRes, body.seq, {reinterpret_cast<const uint8_t*>(rows.data()), rows.size() * sizeof(uint16_t)});
}
