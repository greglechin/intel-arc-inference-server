#pragma once
// b70-visiond's body (docs/20-vision-sidecar.md): the Unix socket, the handshake, and the request loop in front of one
// mqb::media_tower::Engine. Several client streams are accepted and served at once, each on its own worker; the engine lets their
// files into the tower and keeps the rows, as it does for the requests of a server that holds the tower itself.
#include <sys/types.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>

#include "l0/context.h"
#include "mqb/media_tower/engine.h"

namespace mqb::media_tower::remote {

struct DaemonOptions {
  std::string socket_path;
  uint32_t device = 0;  // the L0 device to hold, counted in this process's view (see --device)
  // The read end of a pipe whose write end only the server that owns this daemon holds: its hang-up is that
  // server's end, however it came, and ends the daemon. -1: nobody owns it.
  int lifeline = -1;
  // The towers behind the socket, loaded at open() once the card is in hand.
  std::function<std::shared_ptr<Engine>(l0::Context&)> towers;
};

class Daemon {
 public:
  explicit Daemon(DaemonOptions options);
  ~Daemon();
  // bind, listen, and take the card: an out-of-range --device says so here, at
  // startup, with the visible-card count, instead of at the first file. A socket file left by a
  // dead daemon is replaced at bind; a path a live daemon holds is refused naming the socket, and
  // the refusal leaves that daemon's pathname untouched.
  void open();
  // One line for the log, after open(): the socket, the towers behind it, and whose card it holds.
  std::string describe() const;
  // Poll the listener, accept clients, and serve each stream on its own worker until the process is
  // stopped or the lifeline hangs up.
  [[noreturn]] void run();

 private:
  // Workers own this state, rather than capturing the Daemon object. If run() fails and the
  // object is destroyed, an existing connection can finish without a dangling this pointer.
  struct Shared {
    explicit Shared(DaemonOptions o) : options(std::move(o)) {}
    DaemonOptions options;
    // Destruction is reverse declaration order: the engine must release its device allocations
    // before the Level Zero context that those allocations belong to is destroyed.
    std::shared_ptr<l0::Context> ctx;
    std::shared_ptr<Engine> engine;
  };
  static void serve(const std::shared_ptr<Shared>& shared, int client_fd);
  void remove_socket();   // the path, when it is still the socket this process bound

  std::shared_ptr<Shared> shared_;
  int listen_fd_ = -1;
  bool socket_bound_ = false;   // this process bound the path, and so owns its removal
  dev_t socket_dev_ = 0;        // inode identity of that exact socket file
  ino_t socket_ino_ = 0;
};

}  // namespace mqb::media_tower::remote
