#include "mqb/media_tower/remote/daemon.h"

#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <optional>
#include <print>
#include <span>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <vector>

#include "common/card_fault.h"
#include "mqb/media_tower/remote/client.h"
#include "mqb/media_tower/remote/protocol.h"

namespace mqb::media_tower::remote {
namespace {

void send_rows(Connection& conn, uint32_t seq, const Rows& r) {
  const uint32_t rows = r.grid.rows();
  if (!r.bf16 || rows == 0 || r.bf16->size() % rows != 0 || r.bf16->size() > kMaxPayload / sizeof(uint16_t))
    throw ProtocolError("media: a file's rows do not fill its grid");
  conn.send_json(kEncodeRes, seq, {{"digest", hex(r.digest)},
                                   {"grid", {r.grid.t, r.grid.h, r.grid.w}},
                                   {"width", r.bf16->size() / rows},
                                   {"prepare_s", r.prepare_s},
                                   {"tower_s", r.tower_s}});
  conn.send(kBodyRes, seq, {reinterpret_cast<const uint8_t*>(r.bf16->data()), r.bf16->size() * sizeof(uint16_t)});
}

}  // namespace

Daemon::Daemon(DaemonOptions options) : shared_(std::make_shared<Shared>(std::move(options))) {}

Daemon::~Daemon() {
  if (listen_fd_ >= 0) ::close(listen_fd_);
  remove_socket();
}

void Daemon::remove_socket() {
  // Only a path we bound is ours to remove. The refusal of a path a live daemon holds throws
  // with our socket fd open and that daemon's name on it: closing ours is right, unlinking
  // there would take the live daemon's pathname from every client that connects from then on.
  if (socket_bound_ && socket_ino_ != 0) {
    struct stat current {};
    if (::lstat(shared_->options.socket_path.c_str(), &current) == 0 &&
        current.st_dev == socket_dev_ && current.st_ino == socket_ino_)
      ::unlink(shared_->options.socket_path.c_str());
  }
}

void Daemon::open() {
  try {
    shared_->ctx = std::make_shared<l0::Context>(shared_->options.device);
  } catch (const std::exception& e) {
    throw std::runtime_error("--device " + std::to_string(shared_->options.device) + ": " + e.what());
  }
  listen_fd_ = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (listen_fd_ < 0) throw std::system_error(errno, std::system_category(), "media: socket()");
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  if (shared_->options.socket_path.size() + 1 > sizeof addr.sun_path)
    throw std::runtime_error("media: socket path too long: " + shared_->options.socket_path);
  std::memcpy(addr.sun_path, shared_->options.socket_path.data(), shared_->options.socket_path.size());
  // The file a dead daemon left behind is replaced; the socket of a live one is not. Unlinking
  // first would take the path from the daemon already serving: the clients connected now would
  // keep it, the clients connecting from then on would get the second daemon, and both handshakes
  // would succeed - a split no client could see. bind answers EADDRINUSE only when the path
  // exists, and a connect to it asks whether anything answers: ECONNREFUSED (a file nobody
  // listens on) and ENOENT (the path left with its daemon) are the only answers that prove it
  // dead, and only then is it unlinked and bind retried. A probe that cannot be made, or that
  // reaches a socket its permissions deny (EACCES, and every other answer), leaves the question
  // open - and an open question never unlinks somebody's pathname. A starter that loses that
  // race finds the path taken too, and refuses the same way.
  if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof addr) != 0) {
    if (errno != EADDRINUSE)
      throw std::system_error(errno, std::system_category(), "media: bind " + shared_->options.socket_path);
    const int probe = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (probe < 0)
      throw std::system_error(errno, std::system_category(), "media: probe " + shared_->options.socket_path);
    if (::connect(probe, reinterpret_cast<sockaddr*>(&addr), sizeof addr) == 0) {
      ::close(probe);
      throw std::runtime_error("media: a daemon is already listening on " + shared_->options.socket_path);
    }
    const int why = errno;
    ::close(probe);
    if (why != ECONNREFUSED && why != ENOENT)
      throw std::system_error(why, std::system_category(),
                              "media: not replacing '" + shared_->options.socket_path + "' (cannot tell it is dead)");
    ::unlink(shared_->options.socket_path.c_str());
    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof addr) != 0)
      throw std::system_error(errno, std::system_category(), "media: bind " + shared_->options.socket_path);
  }
  socket_bound_ = true;   // the path answers to this fd from here; its removal at the end is ours
  struct stat bound {};
  if (::lstat(shared_->options.socket_path.c_str(), &bound) != 0)
    throw std::system_error(errno, std::system_category(), "media: stat bound socket");
  socket_dev_ = bound.st_dev;
  socket_ino_ = bound.st_ino;
  // The daemon serves the user who started it and nobody else: the socket answers 0600 the moment
  // it is reachable, so other users on a shared host cannot drive - or DoS - a card they were not
  // given. A socket file already in place from our own bind is the same inode, and a replaced one
  // is freshly created after this path was unlinked, so every reachable state carries the mode.
  if (::chmod(shared_->options.socket_path.c_str(), 0600) != 0)
    throw std::system_error(errno, std::system_category(), "media: chmod " + shared_->options.socket_path);
  if (::listen(listen_fd_, 16) != 0)
    throw std::system_error(errno, std::system_category(), "media: listen " + shared_->options.socket_path);
  shared_->engine = shared_->options.towers(*shared_->ctx);
  if (!shared_->engine) throw std::runtime_error("media: no tower to answer with");
}

std::string Daemon::describe() const {
  return "b70-visiond: listening on " + shared_->options.socket_path + ", device " +
         std::to_string(shared_->options.device) + " '" + shared_->ctx->name() + "', " +
         std::to_string(shared_->ctx->memory_bytes() / 1000000000ULL) + " GB on it";
}

void Daemon::run() {
  for (;;) {
    pollfd fds[2] = {{listen_fd_, POLLIN, 0}, {shared_->options.lifeline, 0, 0}};   // poll skips a lifeline of -1
    int ready;
    do {
      ready = ::poll(fds, 2, -1);
    } while (ready < 0 && errno == EINTR);
    if (ready < 0) throw std::system_error(errno, std::system_category(), "media: poll");
    if (fds[1].revents != 0) {
      // Workers may be inside the driver or a transfer, so nothing is destroyed: the process ends here and
      // the kernel frees the card. The server is gone, so the socket file is this process's to remove.
      remove_socket();
      std::fputs("b70-visiond: the server that started this daemon is gone; the daemon ends\n", stderr);
      std::fflush(stderr);
      std::_Exit(0);
    }
    const pollfd& pfd = fds[0];
    if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))
      throw std::runtime_error("media: listener poll events " + std::to_string(pfd.revents));
    if (!(pfd.revents & POLLIN)) continue;
    const int fd = ::accept(listen_fd_, nullptr, nullptr);
    if (fd < 0) {
      if (errno == EINTR || errno == ECONNABORTED) continue;   // the client hung up before its turn
      if (errno == EMFILE || errno == ENFILE) {   // the client stays in the backlog until a connection closes
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        continue;
      }
      throw std::system_error(errno, std::system_category(), "media: accept");
    }
    try {
      // A connection owns a blocking stream and a worker. The listener remains pollable while that
      // worker waits for a body or a slow peer, so one long-lived client cannot starve the others.
      // The worker owns the shared state, not this daemon object.
      const auto shared = shared_;
      std::thread([shared, fd] {
        try {
          serve(shared, fd);  // the Connection inside closes fd, also on the way out of a throw
        } catch (const std::exception& e) {
          std::print(stderr, "b70-visiond: {}: connection dropped\n", e.what());
        } catch (...) {
          std::print(stderr, "b70-visiond: unknown connection failure\n");
        }
      }).detach();
    } catch (...) {
      ::close(fd);
      throw;
    }
  }
}

void Daemon::serve(const std::shared_ptr<Shared>& shared, int fd) {
  Connection conn(fd);
  Engine& engine = *shared->engine;
  bool greeted = false;
  Frame f;

  // A file's own fault and a host without memory for it are answers; the connection stays. Anything else - a card the
  // driver gave up on, first of all - would fail every later file too: the daemon ends, the request sees its stream
  // break, and the server's next one starts a new daemon.
  const auto encode = [&](const File& file, uint32_t seq) {
    nlohmann::json refusal;
    try {
      const Rows rows = engine.encode(file, engine.probe(file), [] { return false; });
      send_rows(conn, seq, rows);
      return;
    } catch (const std::invalid_argument& e) {
      refusal["error"] = e.what();
    } catch (const std::bad_alloc&) {
      refusal["error"] = "the daemon's host has no memory for this file now";
      refusal["no_memory"] = true;
    } catch (const std::system_error&) {   // the stream, not the tower
      throw;
    } catch (const ProtocolError&) {
      throw;
    } catch (const std::exception& e) {
      std::print(stderr, "b70-visiond: {}; the daemon ends\n", e.what());
      common::exit_faulted();
    }
    conn.send_json(kEncodeRes, seq, refusal);
  };

  for (;;) {
    if (!conn.recv(f)) return;  // the client hung up cleanly
    switch (f.kind) {
      case kHelloReq: {
        greeted = false;
        if (const uint32_t protocol = f.json().value("protocol", 0u); protocol != kProtocol) {
          conn.send_json(kHelloRes, f.seq, {{"error", "the daemon speaks protocol " + std::to_string(kProtocol) +
                                                      ", this client speaks " + std::to_string(protocol)}});
          break;  // the client hangs up on the mismatch; no greet, so no request is served
        }
        nlohmann::json files = nlohmann::json::array();
        for (const Kind kind : {Kind::Image, Kind::Audio})
          if (const Info* const info = engine.info(kind)) {
            const Offer o = offer_of(*info);
            files.push_back({{"kind", std::string(word(kind))}, {"name", o.name}, {"width", o.width},
                             {"most_rows", o.most_rows}, {"bounds", {{"least", o.least}, {"most", o.most}}},
                             {"identity", o.identity}});
          }
        conn.send_json(kHelloRes, f.seq, {{"protocol", kProtocol},
                                          {"device", {{"index", shared->options.device},
                                                      {"name", shared->ctx->name()},
                                                      {"vram_bytes", shared->ctx->memory_bytes()}}},
                                          {"files", files}});
        greeted = true;
      } break;
      case kPing:
        conn.send(kPong, f.seq, {});
        break;
      case kBye:
        return;
      case kEncodeReq: {
        if (!greeted) throw ProtocolError("encode before hello");
        Frame body;
        if (!conn.recv(body) || body.kind != kBodyReq || body.seq != f.seq)
          throw ProtocolError("kEncodeReq was not followed by its body frame");
        const auto req = f.json();
        const std::string format = req.at("format").get<std::string>();
        File file{.kind = kind_named(req.at("kind").get<std::string>()), .format = format,
                  .rate = req.at("rate").get<uint32_t>(), .channels = req.at("channels").get<uint32_t>()};
        std::vector<float> samples;
        if (req.at("samples").get<bool>()) {
          if (body.payload.size() % sizeof(float) != 0) throw ProtocolError("a clip's samples are not whole");
          samples.resize(body.payload.size() / sizeof(float));
          std::memcpy(samples.data(), body.payload.data(), body.payload.size());
          file.samples = samples;
        } else {
          file.bytes = body.payload;
        }
        encode(file, f.seq);
      } break;
      case kLookupReq: {
        if (!greeted) throw ProtocolError("lookup before hello");
        const auto req = f.json();
        if (const std::optional<Rows> rows = engine.kept(kind_named(req.at("kind").get<std::string>()),
                                                         unhex(req.at("key").get<std::string>())))
          send_rows(conn, f.seq, *rows);   // a hit is the encode's answer
        else
          conn.send_json(kLookupRes, f.seq, {{"hit", false}});
      } break;
      default:
        throw ProtocolError("unknown frame kind " + std::to_string(f.kind));
    }
  }
}

}  // namespace mqb::media_tower::remote
