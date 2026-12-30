#include "mqb/media_tower/remote/client.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <utility>

#include <nlohmann/json.hpp>

namespace mqb::media_tower::remote {
namespace {

// The hello's fields with the protocol's words for a malformed hello: which field is missing or of
// another type. nlohmann names a missing key but never the field of a type error, and neither
// says the sidecar's hello is what broke.
const nlohmann::json& want(const nlohmann::json& o, const char* name) {
  if (!o.is_object())
    throw ProtocolError(std::string("media: the sidecar hello has no object to read ") + name + " from");
  const auto it = o.find(name);
  if (it == o.end()) throw ProtocolError(std::string("media: the sidecar hello has no ") + name);
  return *it;
}

template <class T>
T want_as(const nlohmann::json& o, const char* name) {
  try {
    return want(o, name).get<T>();
  } catch (const nlohmann::json::type_error&) {
    throw ProtocolError(std::string("media: the sidecar hello's ") + name + " is of another type");
  }
}

// The daemon listens before its tower is loaded and answers a hello after it: a load takes seconds.
constexpr std::chrono::seconds kHelloWait{60};

Handshake greet_connection(Connection& conn, uint32_t& seq) {
  Handshake hello;
  try {
    const uint32_t greeting_seq = ++seq;
    conn.limit_receive(kHelloWait);
    conn.send_json(kHelloReq, greeting_seq, {{"protocol", kProtocol}});
    Frame f;
    // The answer must carry the greeting's own sequence, as every later response does: a hello that
    // answers some other exchange is not this connection's hello.
    if (!conn.recv(f) || f.kind != kHelloRes || f.seq != greeting_seq)
      throw ProtocolError("media: no hello from the sidecar");
    conn.limit_receive(std::chrono::seconds(0));   // an encode waits its turn behind other files' runs
    const auto j = f.json();
    if (j.contains("error"))
      throw std::runtime_error("media: the sidecar refused the handshake: " + want_as<std::string>(j, "error"));
    hello.protocol = want_as<uint32_t>(j, "protocol");
    hello.device_index = want_as<uint32_t>(want(j, "device"), "index");
    hello.device_name = want_as<std::string>(want(j, "device"), "name");
    hello.vram_bytes = want_as<uint64_t>(want(j, "device"), "vram_bytes");
    for (const auto& f : want(j, "files")) {
      const auto& bounds = want(f, "bounds");
      hello.files.push_back({.kind = kind_named(want_as<std::string>(f, "kind")),
                             .name = want_as<std::string>(f, "name"),
                             .width = want_as<uint32_t>(f, "width"),
                             .most_rows = want_as<uint32_t>(f, "most_rows"),
                             .least = want_as<uint64_t>(bounds, "least"),
                             .most = want_as<uint64_t>(bounds, "most"),
                             .identity = want_as<std::string>(f, "identity")});
    }
    if (hello.protocol != kProtocol)
      throw std::runtime_error("media: sidecar speaks protocol " + std::to_string(hello.protocol) +
                               ", this build speaks " + std::to_string(kProtocol));
    return hello;
  } catch (...) {
    // A malformed or refused greeting leaves no synchronized stream to retry on.
    conn.close();
    throw;
  }
}

bool same_files(const Handshake& a, const Handshake& b) {
  return a.protocol == b.protocol && a.files == b.files;
}

bool same_handshake(const Handshake& a, const Handshake& b) {
  return a.protocol == b.protocol && a.device_index == b.device_index && a.device_name == b.device_name &&
         a.vram_bytes == b.vram_bytes && a.files == b.files;
}

}  // namespace

Offer offer_of(const Info& info) {
  return {.kind = info.kind, .name = std::string(info.name), .width = info.width, .most_rows = info.most_rows,
          .least = info.bounds.least, .most = info.bounds.most, .identity = info.identity};
}

struct Client::ConnectionState {
  std::unique_ptr<Connection> conn;
  Handshake hello;
  uint32_t seq = 0;
  bool busy = false;  // guarded by Client::mu_
};

Client::Client(const std::string& socket_path) : path_(socket_path) {
  auto state = std::make_shared<ConnectionState>();
  initialize(state);
  hello_ = state->hello;
  connections_.push_back(std::move(state));
}

Client::~Client() = default;

Client::Lease::~Lease() noexcept { owner.release(state, healthy); }

void Client::initialize(const std::shared_ptr<ConnectionState>& state) const {
  state->conn = std::make_unique<Connection>(Connection::connect_to(path_));
  state->hello = greet_connection(*state->conn, state->seq);
}

std::shared_ptr<Client::ConnectionState> Client::acquire() {
  std::unique_lock<std::mutex> lock(mu_);
  for (;;) {
    cv_.wait(lock, [&] { return !reconnecting_; });
    if (closed_) throw std::runtime_error("media: the sidecar connection is closed; reconnect() first");
    for (auto& state : connections_)
      if (!state->busy && state->conn) {
        state->busy = true;
        ++active_;
        return state;
      }
    if (connections_.size() < kMaxConnections) {
      // Reserve the slot before dropping the lock. The greeting can then overlap other requests and
      // other greetings, while reconnect()/bye() still wait for this reservation through active_.
      auto state = std::make_shared<ConnectionState>();
      state->busy = true;
      connections_.push_back(state);
      ++active_;
      auto discard = [&] {
        connections_.erase(std::remove(connections_.begin(), connections_.end(), state), connections_.end());
        state->busy = false;
        state->conn.reset();
        --active_;
        discard_idle();
        cv_.notify_all();
      };  // mu_ is held at both call sites
      lock.unlock();
      try {
        initialize(state);
      } catch (...) {
        lock.lock();
        // A greeting failure is a connection failure too. Do not leave the rest of the pool looking
        // usable when the endpoint may have changed or the daemon may have gone away.
        closed_ = true;
        discard();
        throw;
      }
      lock.lock();
      const bool was_closed = closed_;
      const bool compatible = same_handshake(state->hello, hello_);
      if (was_closed || !compatible) {
        closed_ = true;
        discard();
        if (was_closed)
          throw std::runtime_error("media: the sidecar connection is closed; reconnect() first");
        throw ProtocolError("media: the sidecar handshake changed; reconnect() first");
      }
      cv_.notify_all();
      return state;
    }
    cv_.wait(lock);
  }
}

void Client::discard_idle() noexcept {
  for (auto it = connections_.begin(); it != connections_.end();) {
    if ((*it)->busy) {
      ++it;
      continue;
    }
    (*it)->conn.reset();
    it = connections_.erase(it);
  }
}

void Client::release(const std::shared_ptr<ConnectionState>& state, bool healthy) noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  state->busy = false;
  --active_;
  if (!healthy) closed_ = true;
  if (closed_ && !reconnecting_) {
    // A failed stream must not leave healthy-looking siblings open while every new acquisition is
    // rejected. Busy siblings finish their current round trip and are discarded by their leases.
    state->conn.reset();
    discard_idle();
  } else if (!healthy) {
    // reconnect()/bye() still own the remaining streams and will close or say bye to them.
    state->conn.reset();
    connections_.erase(std::remove(connections_.begin(), connections_.end(), state), connections_.end());
  }
  cv_.notify_all();
}

void Client::fail() noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  closed_ = true;
  discard_idle();
  cv_.notify_all();
}

Handshake Client::handshake() const {
  std::lock_guard<std::mutex> lock(mu_);
  return hello_;
}

void Client::reconnect() {
  std::lock_guard<std::mutex> control(control_mu_);
  reconnect_impl(nullptr);
}

void Client::ensure_connected(const Handshake& expected, bool force) {
  std::lock_guard<std::mutex> control(control_mu_);
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (bye_) throw std::runtime_error("media: the sidecar connection is closed; reconnect() first");
    if (!force && !closed_ && same_files(hello_, expected)) return;
  }
  reconnect_impl(&expected);
}

void Client::reconnect_impl(const Handshake* expected) {
  std::unique_lock<std::mutex> lock(mu_);
  reconnecting_ = true;
  closed_ = true;
  cv_.notify_all();
  cv_.wait(lock, [&] { return active_ == 0; });
  auto old = std::move(connections_);
  connections_.clear();
  lock.unlock();
  for (auto& state : old)
    if (state->conn) state->conn->close();

  std::shared_ptr<ConnectionState> fresh;
  try {
    fresh = std::make_shared<ConnectionState>();
    initialize(fresh);
    if (expected != nullptr && !same_files(fresh->hello, *expected))
      throw ProtocolError("media: the sidecar on " + path_ + " changed its files on reconnect; refusing it");
    lock.lock();
    connections_.push_back(fresh);
    hello_ = fresh->hello;
    closed_ = false;
    bye_ = false;
    reconnecting_ = false;
    cv_.notify_all();
  } catch (...) {
    if (!lock.owns_lock()) lock.lock();
    if (fresh) {
      connections_.erase(std::remove(connections_.begin(), connections_.end(), fresh), connections_.end());
      fresh->conn.reset();
    }
    reconnecting_ = false;
    closed_ = true;
    cv_.notify_all();
    throw;
  }
}

Elsewhere::Made Client::encode(const File& file, const Probed& probed, std::span<uint16_t> out) {
  Lease lease{*this, acquire()};
  auto& state = *lease.state;
  auto& conn = *state.conn;
  try {
    Frame f;
    uint32_t seq = ++state.seq;
    const std::string kind(word(file.kind));
    conn.send_json(kLookupReq, seq, {{"kind", kind}, {"key", hex(probed.key)}});
    if (!conn.recv(f) || f.seq != seq || (f.kind != kLookupRes && f.kind != kEncodeRes))
      throw ProtocolError("media: no lookup answer from the daemon");
    if (f.kind == kLookupRes) {
      if (f.json().at("hit").get<bool>()) throw ProtocolError("media: a lookup hit did not return the encode answer");
      // A miss is complete at kLookupRes: neither the encode's request nor its body may reuse its sequence.
      seq = ++state.seq;
      const bool samples = !file.samples.empty();
      conn.send_json(kEncodeReq, seq, {{"kind", kind}, {"format", file.format}, {"rate", file.rate},
                                       {"channels", file.channels}, {"samples", samples}});
      conn.send(kBodyReq, seq, samples ? std::span(reinterpret_cast<const uint8_t*>(file.samples.data()), file.samples.size_bytes())
                                       : file.bytes);
      if (!conn.recv(f) || f.kind != kEncodeRes || f.seq != seq)
        throw ProtocolError("media: no encode answer from the daemon");
    }

    const auto j = f.json();
    if (j.value("no_memory", false)) throw NoMemory();
    if (j.contains("error")) throw Refused("the daemon refused the file: " + j.at("error").get<std::string>());
    const Elsewhere::Made made{.digest = unhex(j.at("digest").get<std::string>()), .prepare_s = j.at("prepare_s").get<double>(),
                               .tower_s = j.at("tower_s").get<double>()};
    const auto grid = j.at("grid").get<std::array<uint32_t, 3>>();
    if (grid != std::array{probed.grid.t, probed.grid.h, probed.grid.w} ||
        uint64_t(probed.grid.rows()) * j.at("width").get<uint32_t>() != out.size())
      throw ProtocolError("media: the daemon's rows are not the ones the file's header gives");
    uint8_t body_kind = 0;
    uint32_t body_seq = 0;
    // The socket writes the little-endian bf16 bytes straight into the caller's rows.
    if (!conn.recv_into(body_kind, body_seq, std::as_writable_bytes(out)) || body_kind != kBodyRes || body_seq != seq)
      throw ProtocolError("media: no rows after the encode answer");
    lease.healthy = true;
    return made;
  } catch (const Refused&) {
    // A refusal of a file is a complete response; the connection is still synchronized.
    lease.healthy = true;
    throw;
  } catch (const NoMemory&) {
    lease.healthy = true;   // as complete a response as a refusal
    throw;
  } catch (...) {
    // A short frame, a bad length or a socket error can leave unread bytes on the stream.
    lease.healthy = false;
    fail();
    throw;
  }
}

bool Client::ping() {
  try {
    Lease lease{*this, acquire()};
    auto& state = *lease.state;
    try {
      const uint32_t seq = ++state.seq;
      state.conn->send(kPing, seq, {});
      Frame f;
      if (!state.conn->recv(f) || f.kind != kPong || f.seq != seq)
        throw ProtocolError("media: no pong from the sidecar");
      lease.healthy = true;
      return true;
    } catch (...) {
      lease.healthy = false;
      fail();
      return false;
    }
  } catch (...) {
    return false;
  }
}

void Client::bye() {
  std::lock_guard<std::mutex> control(control_mu_);
  std::unique_lock<std::mutex> lock(mu_);
  reconnecting_ = true;
  closed_ = true;
  bye_ = true;
  cv_.notify_all();
  cv_.wait(lock, [&] { return active_ == 0; });
  auto old = std::move(connections_);
  connections_.clear();
  lock.unlock();
  for (auto& state : old) {
    if (!state->conn) continue;
    try {
      state->conn->send(kBye, ++state->seq, {});
    } catch (...) {
      // A daemon that is already gone has nothing left to be told; the hangup says the same.
    }
    state->conn->close();
  }
  lock.lock();
  reconnecting_ = false;
  cv_.notify_all();
}

}  // namespace mqb::media_tower::remote
