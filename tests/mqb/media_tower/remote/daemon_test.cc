// The towers in a process of their own, end to end: spawn b70-visiond over the small test family and the driver that is
// not there, drive it with the client, and check what comes back - the greeting, rows byte for byte, the ones it keeps,
// its refusals, and the two recovery paths (a client that said bye and a daemon that died).
// argv: the daemon, a checkpoint of the small family.
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <fcntl.h>
#include <pthread.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "check.h"
#include "l0/context.h"
#include "mqb/media_tower/remote/client.h"
#include "mqb/media_tower/remote/files.h"
#include "mqb/media_tower/remote/protocol.h"

namespace {

std::vector<char*> cstrings(const std::vector<std::string>& v) {
  std::vector<char*> out;
  for (const auto& s : v) out.push_back(const_cast<char*>(s.c_str()));
  out.push_back(nullptr);
  return out;
}

// The one live background daemon, so a CHECK that exits mid-test still leaves no survivor behind.
pid_t live_daemon = -1;

pid_t spawn_background(const std::vector<std::string>& args) {
  const pid_t pid = fork();
  CHECK(pid >= 0);
  if (pid == 0) {
    // Drop the test's stdout/stderr before exec: ctest captures the test through a pipe, and a
    // daemon that inherits that pipe's write end keeps it open after the test exits, so ctest waits
    // forever for an EOF only the (now-orphaned) daemon could deliver. The daemon's words are not
    // what the test asserts - the client's answers are - so /dev/null is the right sink.
    const int null_fd = ::open("/dev/null", O_RDWR);
    CHECK(null_fd >= 0);
    CHECK(::dup2(null_fd, STDOUT_FILENO) >= 0);
    CHECK(::dup2(null_fd, STDERR_FILENO) >= 0);
    if (null_fd > STDERR_FILENO) ::close(null_fd);
    auto argv = cstrings(args);
    execv(argv[0], argv.data());
    std::_Exit(127);
  }
  live_daemon = pid;
  return pid;
}

struct Run {
  int code = -1;
  std::string out;  // stdout+stderr
};

// The daemon to completion with its output collected - the refusals exit by themselves.
Run run_to_end(const std::vector<std::string>& args) {
  int fds[2];
  CHECK(pipe(fds) == 0);
  const pid_t pid = fork();
  CHECK(pid >= 0);
  if (pid == 0) {
    close(fds[0]);
    dup2(fds[1], STDOUT_FILENO);
    dup2(fds[1], STDERR_FILENO);
    close(fds[1]);
    auto argv = cstrings(args);
    execv(argv[0], argv.data());
    std::_Exit(127);
  }
  close(fds[1]);
  Run r;
  char buf[4096];
  ssize_t n;
  while ((n = ::read(fds[0], buf, sizeof buf)) > 0) r.out.append(buf, static_cast<size_t>(n));
  close(fds[0]);
  int status = 0;
  CHECK(waitpid(pid, &status, 0) == pid);
  r.code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
  return r;
}

// Wait for the daemon to accept: connect is retried until the greeting lands (or five seconds pass).
std::unique_ptr<remote::Client> connect_ready(const std::string& path) {
  for (int try_no = 0; try_no < 100; ++try_no) {
    try {
      return std::make_unique<remote::Client>(path);
    } catch (const std::system_error&) {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
  }
  std::fprintf(stderr, "the daemon never came up on %s\n", path.c_str());
  std::exit(1);
}

// The same patience for a restarted daemon greeting through an existing client.
void reconnect_ready(remote::Client& client) {
  for (int try_no = 0; try_no < 100; ++try_no) {
    try {
      client.reconnect();
      return;
    } catch (const std::system_error&) {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
  }
  std::fprintf(stderr, "the restarted daemon never came up\n");
  std::exit(1);
}

void await_readable(int fd) {
  pollfd pfd{fd, POLLIN, 0};
  int ready;
  do {
    ready = ::poll(&pfd, 1, 5000);
  } while (ready < 0 && errno == EINTR);
  CHECK(ready == 1);
}

bool closed_within_one_second(int fd) {
  for (int try_no = 0; try_no < 20; ++try_no) {
    pollfd pfd{fd, POLLIN, 0};
    int ready;
    do {
      ready = ::poll(&pfd, 1, 50);
    } while (ready < 0 && errno == EINTR);
    CHECK(ready >= 0);
    if (ready == 0) continue;
    char byte;
    const ssize_t n = ::recv(fd, &byte, 1, MSG_PEEK | MSG_DONTWAIT);
    if (n == 0) return true;
    if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
    if (n > 0) return false;  // a next request arrived instead of the stream closing
  }
  return false;
}

void expect_quiet_for_100ms(int fd) {
  pollfd pfd{fd, POLLIN, 0};
  int ready;
  do {
    ready = ::poll(&pfd, 1, 100);
  } while (ready < 0 && errno == EINTR);
  CHECK(ready == 0);
}

// A hello as a daemon answers with it, for the fake peers below to alter one detail of.
nlohmann::json good_hello() {
  return {{"protocol", remote::kProtocol},
          {"device", {{"index", 0}, {"name", "fake"}, {"vram_bytes", 123}}},
          {"files", {{{"kind", "image"}, {"name", "a tower"}, {"width", small::kTapHidden}, {"most_rows", 64},
                      {"bounds", {{"least", 0}, {"most", 512}}}, {"identity", "small"}}}}};
}

// A daemon-shaped listener the test drives itself, for hellos a real daemon would never answer
// with: the wrong sequence, a missing field, or one held back until a signal has passed.
struct FakePeer {
  int listen_fd = -1;
  std::string path;
  explicit FakePeer(const std::string& p) : path(p) {
    listen_fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    CHECK(listen_fd >= 0);
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::memcpy(addr.sun_path, path.data(), path.size());
    CHECK(::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof addr) == 0);
    CHECK(::listen(listen_fd, 1) == 0);
  }
  ~FakePeer() {
    if (listen_fd >= 0) ::close(listen_fd);
    ::unlink(path.c_str());
  }
  int accept_one() {
    const int fd = ::accept(listen_fd, nullptr, nullptr);
    CHECK(fd >= 0);
    return fd;
  }
};

}  // namespace

int main(int argc, char** argv) {
  CHECK_EQ(argc, 3);
  // A daemon outliving the test would hold the socket; kill whatever is live if we leave early.
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens: a machine's card lock is not asked for
  std::atexit([] {
    if (live_daemon > 0) kill(live_daemon, SIGKILL);
  });
  const std::string binary = argv[1], model = argv[2];
  const std::string sock = std::string("/tmp/b70-visiond-test-") + std::to_string(::getpid()) + ".sock";

  // Refusals, before any socket is needed.
  {
    Run r = run_to_end({binary, "--model", model});
    CHECK_EQ(r.code, 1);
    CHECK(r.out.find("--socket PATH is required") != std::string::npos);
  }
  {
    Run r = run_to_end({binary, "--device", "x", "--socket", sock});
    CHECK_EQ(r.code, 1);
    CHECK(r.out.find("--device: not a number: x") != std::string::npos);
  }
  {
    Run r = run_to_end({binary, "--nope", "--socket", sock});
    CHECK_EQ(r.code, 1);
    CHECK(r.out.find("unknown flag --nope") != std::string::npos);
  }
  {
    Run r = run_to_end({binary, "--socket", sock});
    CHECK_EQ(r.code, 1);
    CHECK(r.out.find("--model DIR is required") != std::string::npos);
  }
  // An out-of-range card is named at startup, with the visible count.
  {
    Run r = run_to_end({binary, "--socket", sock, "--model", model, "--device", "99"});
    CHECK_EQ(r.code, 1);
    CHECK(r.out.find("--device 99") != std::string::npos);
    CHECK(r.out.find("out of range") != std::string::npos);
  }

  // The happy path.
  pid_t daemon = spawn_background({binary, "--socket", sock, "--model", model});
  auto client = connect_ready(sock);
  const remote::Handshake hello = client->handshake();
  CHECK_EQ(hello.protocol, remote::kProtocol);
  CHECK(!hello.device_name.empty() && hello.vram_bytes != 0);
  CHECK_EQ(hello.device_index, 0u);
  CHECK(hello.files == std::vector{remote::offer_of(small::SmallUnits().info())});

  const std::string image = "the first image";
  const Encoded r1 = encode(*client, image), r2 = encode(*client, image);
  CHECK(r1.rows == tower_rows(image) && r2.rows == r1.rows);
  CHECK(r1.digest == small::SmallUnits().prepare(small::file_of(image)).digest && r2.digest == r1.digest);
  CHECK(!r1.kept && r2.kept);
  const Encoded r3 = encode(*client, "a second image, of more rows");
  CHECK(!r3.kept && r3.digest != r1.digest && r3.rows == tower_rows("a second image, of more rows"));

  // A file refused and a host without memory for one are two answers (the request's 400 and 503), and
  // the connection stays after both. (What else a tower throws ends the daemon: process_test.)
  {
    bool refused = false, no_memory = false;
    try {
      (void)encode(*client, "fake:refuse");
    } catch (const remote::Refused& e) {
      refused = std::string(e.what()).find("the file is refused") != std::string::npos;
    }
    CHECK(refused);
    try {
      (void)encode(*client, "fake:no memory");
    } catch (const std::bad_alloc&) {
      no_memory = true;
    }
    CHECK(no_memory);
    CHECK(client->ping());
  }

  // Several server threads share one client: each round trip has a stream to itself. Were two on one, they would
  // read each other's frames and the sequence checks throw.
  {
    constexpr int kThreads = 4, kEach = 6;
    std::vector<Encoded> golden;
    for (int i = 0; i < kEach; ++i) golden.push_back(encode(*client, "thread image " + std::to_string(i)));
    std::atomic<int> bad{0};
    std::vector<std::thread> workers;
    for (int t = 0; t < kThreads; ++t) {
      workers.emplace_back([&] {
        try {
          for (int i = 0; i < kEach; ++i) {
            const auto r = encode(*client, "thread image " + std::to_string(i));
            if (r.digest != golden[i].digest || r.rows != golden[i].rows) ++bad;
          }
          if (!client->ping()) ++bad;
        } catch (const std::exception&) {
          ++bad;
        }
      });
    }
    for (auto& w : workers) w.join();
    CHECK_EQ(bad.load(), 0);
  }

  // Overlapping calls must use separate streams. Hold the first lookup until the second has
  // greeted and sent its own lookup; a single round-trip mutex cannot satisfy this peer.
  {
    const std::string path = sock + "-pool";
    FakePeer peer(path);
    std::atomic<bool> first_lookup{false};
    std::thread answering([&] {
      remote::Connection first(peer.accept_one());
      remote::Frame hello_req;
      CHECK(first.recv(hello_req));
      auto hello = good_hello();
      first.send_json(remote::kHelloRes, hello_req.seq, hello);
      remote::Frame first_lookup_frame;
      CHECK(first.recv(first_lookup_frame));
      CHECK_EQ(int(first_lookup_frame.kind), int(remote::kLookupReq));
      first_lookup = true;

      pollfd pfd{peer.listen_fd, POLLIN, 0};
      int ready;
      do {
        ready = ::poll(&pfd, 1, 5000);
      } while (ready < 0 && errno == EINTR);
      CHECK(ready == 1);  // the second call must have opened a connection
      remote::Connection second(peer.accept_one());
      CHECK(second.recv(hello_req));
      second.send_json(remote::kHelloRes, hello_req.seq, hello);
      remote::Frame second_lookup;
      CHECK(second.recv(second_lookup));
      CHECK_EQ(int(second_lookup.kind), int(remote::kLookupReq));

      auto answer = [&](remote::Connection& conn, remote::Frame& lookup) {
        conn.send_json(remote::kLookupRes, lookup.seq, {{"hit", false}});
        remote::Frame req;
        CHECK(conn.recv(req));
        CHECK_EQ(int(req.kind), int(remote::kEncodeReq));
        CHECK(req.seq != lookup.seq);
        remote::Frame body;
        CHECK(conn.recv(body));
        CHECK_EQ(int(body.kind), int(remote::kBodyReq));
        CHECK_EQ(body.seq, req.seq);
        send_rows(conn, body);
      };
      answer(first, first_lookup_frame);
      answer(second, second_lookup);
    });

    remote::Client client(path);
    Encoded first_result, second_result;
    std::atomic<int> bad{0};
    std::thread first([&] {
      try {
        first_result = encode(client, "pool first");
      } catch (...) {
        ++bad;
      }
    });
    for (int i = 0; i < 100 && !first_lookup.load(); ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    CHECK(first_lookup.load());
    std::thread second([&] {
      try {
        second_result = encode(client, "pool second");
      } catch (...) {
        ++bad;
      }
    });
    first.join();
    second.join();
    answering.join();
    CHECK_EQ(bad.load(), 0);
    CHECK(first_result.digest == server::sha256("pool first", 10));
    CHECK(second_result.digest == server::sha256("pool second", 11));
    CHECK(first_result.rows == peer_rows(10));
    CHECK(second_result.rows == peer_rows(11));
  }

  // reconnect() waits for an active lease before replacing its connections.
  {
    const std::string path = sock + "-reconnect-active";
    FakePeer peer(path);
    std::atomic<bool> first_lookup{false};
    std::atomic<bool> control_started{false};
    std::atomic<bool> reconnect_done{false};
    std::atomic<bool> second_done{false};
    const std::string first_image = "held reconnect";
    std::thread answering([&] {
      remote::Connection first(peer.accept_one());
      remote::Frame hello_req;
      CHECK(first.recv(hello_req));
      auto hello = good_hello();
      first.send_json(remote::kHelloRes, hello_req.seq, hello);
      remote::Frame lookup;
      CHECK(first.recv(lookup));
      CHECK_EQ(int(lookup.kind), int(remote::kLookupReq));
      first_lookup = true;
      for (int i = 0; i < 100 && !control_started.load(); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      CHECK(control_started.load());
      expect_quiet_for_100ms(peer.listen_fd);
      first.send_json(remote::kLookupRes, lookup.seq, {{"hit", false}});
      remote::Frame req;
      CHECK(first.recv(req));
      CHECK_EQ(int(req.kind), int(remote::kEncodeReq));
      remote::Frame body;
      CHECK(first.recv(body));
      CHECK_EQ(body.seq, req.seq);
      send_rows(first, body);
      await_readable(peer.listen_fd);
      remote::Connection second(peer.accept_one());
      remote::Frame second_hello;
      CHECK(second.recv(second_hello));
      second.send_json(remote::kHelloRes, second_hello.seq, hello);
      for (int i = 0; i < 100 && !second_done.load(); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      CHECK(second_done.load());
    });
    remote::Client client(path);
    Encoded first_result;
    std::atomic<int> bad{0};
    std::thread first([&] {
      try {
        first_result = encode(client, first_image);
      } catch (...) {
        ++bad;
      }
    });
    for (int i = 0; i < 100 && !first_lookup.load(); ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    CHECK(first_lookup.load());
    std::thread control([&] {
      control_started = true;
      try {
        client.reconnect();
        reconnect_done = true;
      } catch (...) {
        ++bad;
      }
    });
    first.join();
    control.join();
    CHECK(reconnect_done.load());
    second_done = true;
    answering.join();
    CHECK_EQ(bad.load(), 0);
    CHECK(first_result.digest == server::sha256(first_image.data(), first_image.size()));
    CHECK(first_result.rows == peer_rows(first_image.size()));
    CHECK_EQ(client.handshake().device_name, std::string("fake"));
  }

  // bye() likewise waits for the active round trip before sending its final frame.
  {
    const std::string path = sock + "-bye-active";
    FakePeer peer(path);
    std::atomic<bool> first_lookup{false};
    std::atomic<bool> control_started{false};
    std::atomic<bool> bye_done{false};
    const std::string first_image = "held bye";
    std::thread answering([&] {
      const int first_fd = peer.accept_one();
      remote::Connection first(first_fd);
      remote::Frame hello_req;
      CHECK(first.recv(hello_req));
      auto hello = good_hello();
      first.send_json(remote::kHelloRes, hello_req.seq, hello);
      remote::Frame lookup;
      CHECK(first.recv(lookup));
      CHECK_EQ(int(lookup.kind), int(remote::kLookupReq));
      first_lookup = true;
      for (int i = 0; i < 100 && !control_started.load(); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      CHECK(control_started.load());
      expect_quiet_for_100ms(first_fd);
      first.send_json(remote::kLookupRes, lookup.seq, {{"hit", false}});
      remote::Frame req;
      CHECK(first.recv(req));
      CHECK_EQ(int(req.kind), int(remote::kEncodeReq));
      remote::Frame body;
      CHECK(first.recv(body));
      CHECK_EQ(body.seq, req.seq);
      send_rows(first, body);
      await_readable(first_fd);
      remote::Frame bye;
      CHECK(first.recv(bye));
      CHECK_EQ(int(bye.kind), int(remote::kBye));
    });
    remote::Client client(path);
    Encoded first_result;
    std::atomic<int> bad{0};
    std::thread first([&] {
      try {
        first_result = encode(client, first_image);
      } catch (...) {
        ++bad;
      }
    });
    for (int i = 0; i < 100 && !first_lookup.load(); ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    CHECK(first_lookup.load());
    std::thread control([&] {
      control_started = true;
      try {
        client.bye();
        bye_done = true;
      } catch (...) {
        ++bad;
      }
    });
    first.join();
    control.join();
    answering.join();
    CHECK_EQ(bad.load(), 0);
    CHECK(bye_done.load());
    CHECK(first_result.digest == server::sha256(first_image.data(), first_image.size()));
    CHECK(first_result.rows == peer_rows(first_image.size()));
    CHECK(!client.ping());
  }

  // A lazy connection may not silently change the device or the files. The first request can finish,
  // but its lease must not make the failed client look reusable afterwards.
  {
    const std::string path = sock + "-pool-handshake";
    FakePeer peer(path);
    std::atomic<bool> first_lookup{false};
    std::atomic<bool> mismatch_seen{false};
    const std::string first_image = "held first";
    std::thread answering([&] {
      remote::Connection first(peer.accept_one());
      remote::Frame hello_req;
      CHECK(first.recv(hello_req));
      auto hello = good_hello();
      first.send_json(remote::kHelloRes, hello_req.seq, hello);
      remote::Frame first_lookup_frame;
      CHECK(first.recv(first_lookup_frame));
      CHECK_EQ(int(first_lookup_frame.kind), int(remote::kLookupReq));
      first_lookup = true;

      pollfd pfd{peer.listen_fd, POLLIN, 0};
      int ready;
      do {
        ready = ::poll(&pfd, 1, 5000);
      } while (ready < 0 && errno == EINTR);
      CHECK(ready == 1);
      remote::Connection second(peer.accept_one());
      CHECK(second.recv(hello_req));
      auto changed = hello;
      changed["device"]["name"] = "another fake";
      second.send_json(remote::kHelloRes, hello_req.seq, changed);

      for (int i = 0; i < 100 && !mismatch_seen.load(); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      CHECK(mismatch_seen.load());
      first.send_json(remote::kLookupRes, first_lookup_frame.seq, {{"hit", false}});
      remote::Frame req;
      CHECK(first.recv(req));
      CHECK_EQ(int(req.kind), int(remote::kEncodeReq));
      remote::Frame body;
      CHECK(first.recv(body));
      CHECK_EQ(int(body.kind), int(remote::kBodyReq));
      CHECK_EQ(body.seq, req.seq);
      send_rows(first, body);
    });

    remote::Client client(path);
    Encoded first_result;
    std::atomic<int> bad{0};
    std::thread first([&] {
      try {
        first_result = encode(client, first_image);
      } catch (...) {
        ++bad;
      }
    });
    for (int i = 0; i < 100 && !first_lookup.load(); ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    CHECK(first_lookup.load());
    std::thread second([&] {
      try {
        (void)encode(client, "changed handshake");
        ++bad;
      } catch (const remote::ProtocolError& e) {
        if (std::string(e.what()).find("handshake changed") != std::string::npos)
          mismatch_seen = true;
        else
          ++bad;
      } catch (...) {
        ++bad;
      }
    });
    first.join();
    second.join();
    answering.join();
    CHECK_EQ(bad.load(), 0);
    CHECK(mismatch_seen.load());
    CHECK(first_result.digest == server::sha256(first_image.data(), first_image.size()));
    CHECK(first_result.rows == peer_rows(first_image.size()));
    CHECK(!client.ping());
  }

  // A lazy greeting failure closes the client, while the request already on the first
  // connection can finish. The failed acquisition must not leave an idle sibling looking reusable.
  {
    const std::string path = sock + "-greeting-failure";
    FakePeer peer(path);
    std::atomic<bool> first_lookup{false};
    std::atomic<bool> second_done{false};
    const std::string first_image = "held greeting first";
    std::thread answering([&] {
      remote::Connection first(peer.accept_one());
      remote::Frame hello_req;
      CHECK(first.recv(hello_req));
      auto hello = good_hello();
      first.send_json(remote::kHelloRes, hello_req.seq, hello);
      remote::Frame first_lookup_frame;
      CHECK(first.recv(first_lookup_frame));
      CHECK_EQ(int(first_lookup_frame.kind), int(remote::kLookupReq));
      first_lookup = true;
      pollfd pfd{peer.listen_fd, POLLIN, 0};
      int ready;
      do {
        ready = ::poll(&pfd, 1, 5000);
      } while (ready < 0 && errno == EINTR);
      CHECK(ready == 1);
      remote::Connection second(peer.accept_one());
      remote::Frame second_hello;
      CHECK(second.recv(second_hello));
      second.close();
      for (int i = 0; i < 100 && !second_done.load(); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      CHECK(second_done.load());
      first.send_json(remote::kLookupRes, first_lookup_frame.seq, {{"hit", false}});
      remote::Frame req;
      CHECK(first.recv(req));
      CHECK_EQ(int(req.kind), int(remote::kEncodeReq));
      remote::Frame body;
      CHECK(first.recv(body));
      CHECK_EQ(body.seq, req.seq);
      send_rows(first, body);
    });
    remote::Client client(path);
    Encoded first_result;
    std::atomic<int> bad{0};
    std::thread first([&] {
      try {
        first_result = encode(client, first_image);
      } catch (...) {
        ++bad;
      }
    });
    for (int i = 0; i < 100 && !first_lookup.load(); ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    CHECK(first_lookup.load());
    std::thread second([&] {
      try {
        (void)encode(client, "failed greeting");
        ++bad;
      } catch (const remote::ProtocolError&) {
      } catch (...) {
        ++bad;
      }
      second_done = true;
    });
    first.join();
    second.join();
    answering.join();
    CHECK_EQ(bad.load(), 0);
    CHECK(second_done.load());
    CHECK(first_result.digest == server::sha256(first_image.data(), first_image.size()));
    CHECK(first_result.rows == peer_rows(first_image.size()));
    CHECK(!client.ping());
  }

  // A client that stops halfway through a body must not prevent another client's greeting or lookup.
  {
    const int slow_fd = remote::Connection::connect_to(sock);
    remote::Connection slow(slow_fd);
    slow.send_json(remote::kHelloReq, 1, {{"protocol", remote::kProtocol}});
    await_readable(slow_fd);
    remote::Frame hello;
    CHECK(slow.recv(hello));
    CHECK_EQ(int(hello.kind), int(remote::kHelloRes));
    slow.send_json(remote::kEncodeReq, 2, {{"kind", "image"}, {"format", ""}, {"rate", 0}, {"channels", 1}, {"samples", false}});  // no body yet

    const int other_fd = remote::Connection::connect_to(sock);
    remote::Connection other(other_fd);
    other.send_json(remote::kHelloReq, 1, {{"protocol", remote::kProtocol}});
    await_readable(other_fd);
    remote::Frame other_hello;
    CHECK(other.recv(other_hello));
    CHECK_EQ(int(other_hello.kind), int(remote::kHelloRes));
    other.send_json(remote::kLookupReq, 2,
                    {{"kind", "image"}, {"key", server::sha256_hex("other client", 12)}});
    await_readable(other_fd);
    remote::Frame lookup;
    CHECK(other.recv(lookup));
    CHECK_EQ(int(lookup.kind), int(remote::kLookupRes));
    CHECK_EQ(lookup.seq, 2u);
    CHECK(!lookup.json().at("hit").get<bool>());
    other.send(remote::kBye, 3, {});
    other.close();
    slow.close();
    CHECK(client->ping());
  }

  // A client that is done says bye; the daemon keeps listening, and reconnecting greets it afresh.
  client->bye();
  client->reconnect();
  CHECK(encode(*client, image).rows == r1.rows);

  // A peer that speaks garbage is dropped, and the real client does not notice.
  {
    const int raw = remote::Connection::connect_to(sock);
    const uint8_t junk[20] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
    CHECK(::write(raw, junk, sizeof junk) == static_cast<ssize_t>(sizeof junk));
    ::close(raw);
  }
  CHECK(client->ping());
  CHECK(encode(*client, image).rows == r1.rows);

  // A second daemon on the path of a live one refuses to start: taking the pathname from the
  // first would send new clients to the second while old ones stayed on the first, both greeted
  // and neither the wiser. The first keeps the path and keeps answering.
  {
    const std::string out_path = sock + ".second";
    const pid_t second = fork();
    CHECK(second >= 0);
    if (second == 0) {
      const int out = ::open(out_path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0600);
      CHECK(out >= 0);
      CHECK(::dup2(out, STDOUT_FILENO) >= 0);
      CHECK(::dup2(out, STDERR_FILENO) >= 0);
      if (out > STDERR_FILENO) ::close(out);
      const std::vector<std::string> args = {binary, "--socket", sock, "--model", model};
      auto argv = cstrings(args);
      execv(argv[0], argv.data());
      std::_Exit(127);
    }
    int status = 0;
    bool exited = false;
    for (int try_no = 0; try_no < 200 && !exited; ++try_no) {  // the refusal is immediate; 10 s is plenty
      exited = waitpid(second, &status, WNOHANG) == second;
      if (!exited) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    if (!exited) {  // a daemon that started at all never leaves; reap it and let the CHECK speak
      kill(second, SIGKILL);
      CHECK(waitpid(second, &status, 0) == second);
    }
    CHECK(exited);
    CHECK_EQ(WEXITSTATUS(status), 1);
    std::string out;
    if (std::FILE* f = std::fopen(out_path.c_str(), "rb")) {
      for (int c = std::fgetc(f); c != EOF; c = std::fgetc(f)) out += static_cast<char>(c);
      std::fclose(f);
    }
    ::unlink(out_path.c_str());
    CHECK(out.find("already listening on " + sock) != std::string::npos);
    CHECK(encode(*client, image).rows == r1.rows);
    // The refused daemon left the pathname where it found it: the connected client proves the
    // inode, and a client new to the path proves the name still answers to that daemon.
    {
      const int fresh = remote::Connection::connect_to(sock);
      CHECK(fresh >= 0);
      ::close(fresh);
    }
  }

  // A probe that gets neither an answer nor a dead-endpoint error cannot prove the path dead,
  // and an unproven path is never unlinked: a socket of another type (a datagram one, which answers
  // a connect with EPROTOTYPE to every user, root included) is refused by name, inode and all.
  {
    const std::string path = sock + "-locked";
    const int locked = ::socket(AF_UNIX, SOCK_DGRAM, 0);
    CHECK(locked >= 0);
    sockaddr_un locked_addr{};
    locked_addr.sun_family = AF_UNIX;
    std::memcpy(locked_addr.sun_path, path.c_str(), path.size());
    CHECK(::bind(locked, reinterpret_cast<sockaddr*>(&locked_addr), sizeof locked_addr) == 0);
    struct stat bound{};
    CHECK(::stat(path.c_str(), &bound) == 0);   // the identity the pathname must keep
    const std::string out_path = path + ".out";
    const pid_t locked_daemon = fork();
    CHECK(locked_daemon >= 0);
    if (locked_daemon == 0) {
      const int out = ::open(out_path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0600);
      CHECK(out >= 0);
      CHECK(::dup2(out, STDOUT_FILENO) >= 0);
      CHECK(::dup2(out, STDERR_FILENO) >= 0);
      if (out > STDERR_FILENO) ::close(out);
      const std::vector<std::string> args = {binary, "--socket", path, "--model", model};
      auto argv = cstrings(args);
      execv(argv[0], argv.data());
      std::_Exit(127);
    }
    int status = 0;
    bool exited = false;
    for (int try_no = 0; try_no < 60 && !exited; ++try_no) {   // the refusal is immediate; 3 s is plenty
      exited = waitpid(locked_daemon, &status, WNOHANG) == locked_daemon;
      if (!exited) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    if (!exited) {  // a daemon that took the name serves on: end it and let the CHECKs speak
      kill(locked_daemon, SIGKILL);
      CHECK(waitpid(locked_daemon, &status, 0) == locked_daemon);
    }
    CHECK(exited);   // a refusal exits; a daemon that rebound the stolen path never would
    std::string out;
    if (std::FILE* f = std::fopen(out_path.c_str(), "rb")) {
      for (int c = std::fgetc(f); c != EOF; c = std::fgetc(f)) out += static_cast<char>(c);
      std::fclose(f);
    }
    ::unlink(out_path.c_str());
    CHECK(out.find("not replacing '" + path + "'") != std::string::npos);
    struct stat at_path{};
    CHECK(::stat(path.c_str(), &at_path) == 0);
    // The same inode under the same name - fstat of the fd is no guide here: a socket's fd
    // answers with its sockfs identity, never the bound path's, so only path over time proves
    // the refusal left the file alone.
    CHECK(at_path.st_dev == bound.st_dev && at_path.st_ino == bound.st_ino);
    CHECK(S_ISSOCK(at_path.st_mode) && at_path.st_mode == bound.st_mode);
    ::close(locked);
    ::unlink(path.c_str());
  }

  // A refusal is a complete response: the connection remains usable. The encode after a lookup's miss has a fresh
  // sequence.
  {
    const std::string path = sock + "-refusals";
    FakePeer peer(path);
    std::thread answering([&] {
      remote::Connection conn(peer.accept_one());
      remote::Frame f;
      CHECK(conn.recv(f));
      conn.send_json(remote::kHelloRes, f.seq, good_hello());
      remote::Frame lookup;
      CHECK(conn.recv(lookup));
      CHECK_EQ(int(lookup.kind), int(remote::kLookupReq));
      conn.send_json(remote::kLookupRes, lookup.seq, {{"hit", false}});
      remote::Frame req, body, ping;
      CHECK(conn.recv(req));
      CHECK_EQ(int(req.kind), int(remote::kEncodeReq));
      CHECK(req.seq != lookup.seq);
      CHECK(conn.recv(body));
      CHECK_EQ(int(body.kind), int(remote::kBodyReq));
      CHECK_EQ(body.seq, req.seq);
      conn.send_json(remote::kEncodeRes, req.seq, {{"error", "encode refusal"}});
      CHECK(conn.recv(ping));
      CHECK_EQ(int(ping.kind), int(remote::kPing));
      conn.send(remote::kPong, ping.seq, {});
    });
    remote::Client client(path);
    std::string why;
    try {
      (void)encode(client, "encode bad");
    } catch (const remote::Refused& e) {
      why = e.what();
    }
    CHECK(why.find("encode refusal") != std::string::npos);
    CHECK(client.ping());
    answering.join();
  }

  // A body length mismatch is a protocol fault, not a refusal of the file. The client closes the
  // stream rather than leaving the unread short body to poison the next request.
  {
    const std::string path = sock + "-short-body";
    FakePeer peer(path);
    std::thread answering([&] {
      const int fd = peer.accept_one();
      remote::Connection conn(fd);
      remote::Frame hello_req;
      CHECK(conn.recv(hello_req));
      nlohmann::json hello = good_hello();
      conn.send_json(remote::kHelloRes, hello_req.seq, hello);
      remote::Frame lookup;
      CHECK(conn.recv(lookup));
      conn.send_json(remote::kLookupRes, lookup.seq, {{"hit", false}});
      remote::Frame req;
      CHECK(conn.recv(req));
      CHECK_EQ(int(req.kind), int(remote::kEncodeReq));
      remote::Frame body;
      CHECK(conn.recv(body));
      CHECK_EQ(int(body.kind), int(remote::kBodyReq));
      conn.send_json(remote::kEncodeRes, req.seq, peer_answer(body));
      const uint8_t short_row[2] = {0, 0};
      conn.send(remote::kBodyRes, req.seq, {short_row, sizeof short_row});
      CHECK(closed_within_one_second(fd));
    });
    remote::Client client(path);
    bool protocol_error = false;
    try {
      (void)encode(client, "short rows");
    } catch (const remote::ProtocolError&) {
      protocol_error = true;
    }
    CHECK(protocol_error);
    answering.join();
    CHECK(!client.ping());
  }

  // A hello that answers another conversation's sequence is refused like no hello at all.
  {
    const std::string path = sock + "-seq";
    FakePeer peer(path);
    std::thread answering([&] {
      remote::Connection conn(peer.accept_one());
      remote::Frame f;
      CHECK(conn.recv(f));
      conn.send_json(remote::kHelloRes, f.seq + 1, good_hello());
    });
    bool threw = false;
    try {
      const remote::Client client(path);
    } catch (const remote::ProtocolError&) {
      threw = true;
    }
    answering.join();
    CHECK(threw);
  }

  // A hello missing a field says which one; the JSON library's words would not name the hello.
  {
    const std::string path = sock + "-malformed";
    FakePeer peer(path);
    std::thread answering([&] {
      remote::Connection conn(peer.accept_one());
      remote::Frame f;
      CHECK(conn.recv(f));
      nlohmann::json j = good_hello();
      j["device"].erase("name");
      conn.send_json(remote::kHelloRes, f.seq, j);
    });
    std::string what;
    try {
      const remote::Client client(path);
    } catch (const std::exception& e) {
      what = e.what();
    }
    answering.join();
    CHECK(what.find("the sidecar hello has no name") != std::string::npos);
  }

  // A signal delivered while a frame is being read interrupts the read (EINTR) - a lifecycle
  // signal is a normal event for a supervised process, not a reason to drop a healthy connection.
  {
    struct sigaction hold{};
    hold.sa_handler = [](int) {};  // no SA_RESTART: the read must answer with EINTR
    CHECK(sigaction(SIGUSR1, &hold, nullptr) == 0);
    const std::string path = sock + "-eintr";
    FakePeer peer(path);
    const pthread_t reader = pthread_self();
    std::thread answering([&] {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));  // long past the read getting under way
      CHECK(pthread_kill(reader, SIGUSR1) == 0);
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      remote::Connection conn(peer.accept_one());
      remote::Frame f;
      CHECK(conn.recv(f));
      conn.send_json(remote::kHelloRes, f.seq, good_hello());
    });
    bool threw = false;
    try {
      const remote::Client client(path);
    } catch (const std::exception&) {
      threw = true;
    }
    answering.join();
    struct sigaction back_to_default{};
    back_to_default.sa_handler = SIG_DFL;
    CHECK(sigaction(SIGUSR1, &back_to_default, nullptr) == 0);
    CHECK(!threw);
  }

  // A request recovers the connection by itself. It reconnects after a failure, but an
  // intentional bye() remains terminal until reconnect() is called explicitly.
  {
    const std::string path = sock + "-ensure";
    FakePeer peer(path);
    std::thread answering([&] {
      remote::Connection first(peer.accept_one());
      remote::Frame hello_req;
      CHECK(first.recv(hello_req));
      auto hello = good_hello();
      first.send_json(remote::kHelloRes, hello_req.seq, hello);
      remote::Frame lookup;
      CHECK(first.recv(lookup));
      first.close();

      remote::Connection second(peer.accept_one());
      CHECK(second.recv(hello_req));
      hello["device"]["index"] = 1;
      hello["device"]["vram_bytes"] = 456;
      second.send_json(remote::kHelloRes, hello_req.seq, hello);
      CHECK(second.recv(lookup));
      second.send_json(remote::kLookupRes, lookup.seq, {{"hit", false}});
      remote::Frame req;
      CHECK(second.recv(req));
      CHECK_EQ(int(req.kind), int(remote::kEncodeReq));
      remote::Frame body;
      CHECK(second.recv(body));
      CHECK_EQ(body.seq, req.seq);
      send_rows(second, body);

      remote::Frame bye;
      CHECK(second.recv(bye));
      CHECK_EQ(int(bye.kind), int(remote::kBye));
    });
    remote::Client client(path);
    const auto expected = client.handshake();
    bool failed = false;
    try {
      (void)encode(client, "ensure failure");
    } catch (const std::exception&) {
      failed = true;
    }
    CHECK(failed);
    client.ensure_connected(expected);
    // The device may be another one on replacement, the files it encodes may not.
    client.ensure_connected(expected);
    const auto result = encode(client, "ensure recovered");
    CHECK(result.rows == peer_rows(16));
    client.bye();
    bool terminal = false;
    try {
      client.ensure_connected(expected);
    } catch (const std::runtime_error&) {
      terminal = true;
    }
    CHECK(terminal);
    answering.join();
  }

  // A replacement that offers other files is refused, and the client remains closed
  // until a compatible replacement can be greeted.
  {
    const std::string path = sock + "-ensure-mismatch";
    FakePeer peer(path);
    nlohmann::json initial = good_hello();
    std::thread answering([&] {
      remote::Connection first(peer.accept_one());
      remote::Frame hello_req;
      CHECK(first.recv(hello_req));
      first.send_json(remote::kHelloRes, hello_req.seq, initial);
      remote::Frame lookup;
      CHECK(first.recv(lookup));
      first.close();

      remote::Connection second(peer.accept_one());
      CHECK(second.recv(hello_req));
      auto different = initial;
      different["files"][0]["identity"] = "another release";
      second.send_json(remote::kHelloRes, hello_req.seq, different);

      remote::Connection third(peer.accept_one());
      CHECK(third.recv(hello_req));
      auto compatible = initial;
      third.send_json(remote::kHelloRes, hello_req.seq, compatible);
      remote::Frame bye;
      CHECK(third.recv(bye));
      CHECK_EQ(int(bye.kind), int(remote::kBye));
    });
    remote::Client client(path);
    const auto expected = client.handshake();
    bool failed = false;
    try {
      (void)encode(client, "ensure mismatch failure");
    } catch (const std::exception&) {
      failed = true;
    }
    CHECK(failed);
    bool refused = false;
    try {
      client.ensure_connected(expected);
    } catch (const remote::ProtocolError&) {
      refused = true;
    }
    CHECK(refused);
    // A rejected replacement leaves the client closed, so a later compatible peer can recover it.
    client.ensure_connected(expected);
    client.bye();
    answering.join();
  }

  // A daemon that died: ping says so, encode says so, and the one that comes back answers again.
  int dstat = 0;
  CHECK(kill(daemon, SIGKILL) == 0);
  CHECK(waitpid(daemon, &dstat, 0) == daemon);
  CHECK(!client->ping());
  bool threw = false;
  try {
    encode(*client, image);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHECK(threw);
  daemon = spawn_background({binary, "--socket", sock, "--model", model});
  reconnect_ready(*client);
  CHECK(encode(*client, image).rows == r1.rows);
  client->bye();
  // The last daemon goes with SIGTERM, like any supervised process.
  CHECK(kill(daemon, SIGTERM) == 0);
  CHECK(waitpid(daemon, &dstat, 0) == daemon);
  live_daemon = -1;  // reaped: nothing left for the atexit hook to kill
  CHECK(WIFSIGNALED(dstat) && WTERMSIG(dstat) == SIGTERM);
  unlink(sock.c_str());   // a signal-killed daemon cannot remove its socket file; do not leave it in /tmp

  std::printf("media_remote_test ok\n");
  return 0;
}
