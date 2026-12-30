// A start whose towers lie in a process of their own (mqb/media_tower/start.h, mqb/media_tower/remote/remote.h), over the small test family
// and the driver that is not there. The daemon beside this program is started, encodes and is stopped:
//   - a file has the rows and the digest this process gives it with the tower in it, and is sent once
//   - a file the daemon refuses is refused here, and one it has no memory for is std::bad_alloc
//   - a daemon that is gone fails the request that finds it so, and the next one has a new daemon
//   - a daemon that encodes other files than the start asks for is refused by what differs
// argv: a checkpoint of the small family.
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "check.h"
#include "l0/context.h"
#include "l0/ze_null.h"
#include "model/registry.h"
#include "model/small_family/small_family.h"
#include "model/small_family/small_media.h"
#include "mqb/media_tower/remote/process.h"
#include "mqb/media_tower/start.h"

namespace {

mqb::media_tower::Rows encode(mqb::media_tower::Engine& e, const std::string& text) {
  const mqb::media_tower::File file = small::file_of(text);
  return e.encode(file, e.probe(file), [] { return false; });
}
template <class E>
std::string thrown(mqb::media_tower::Engine& e, const std::string& text) {
  try {
    (void)encode(e, text);
  } catch (const E& why) {
    return why.what();
  }
  CHECK(!"nothing of the kind was thrown");
  return {};
}
// The process whose parent this one is.
pid_t child() {
  std::FILE* const f = std::fopen(("/proc/self/task/" + std::to_string(::getpid()) + "/children").c_str(), "r");
  int pid = -1;
  CHECK(f != nullptr && std::fscanf(f, "%d", &pid) == 1);
  std::fclose(f);
  return pid;
}

// Waits for its end and leaves it for the next request to collect.
void ended(pid_t pid) {
  siginfo_t info{};
  CHECK(::waitid(P_PID, pid, &info, WEXITED | WNOWAIT) == 0);
}

}  // namespace

int main(int argc, char** argv) {
  CHECK_EQ(argc, 2);
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens: a machine's card lock is not asked for
  ze_null::cards(2);
  ze_null::whole(true);
  l0::Context first(0), second(first, 1);
  l0::Context* const cards[] = {&first, &second};
  const std::array<uint32_t, 2> devices{0, 1};
  const std::string dir = argv[1];
  const model::CheckpointFacts served{.dir = dir, .model_type = "small", .hidden = small::kTapHidden};
  const model::ModelFamily* const family = model::family_of(served);
  CHECK(family != nullptr);
  const size_t g = size_t(1) << 30;

  mqb::media_tower::Start here(*family, served, {.vision = "on"}), there(*family, served, {.vision = "on", .sidecar = "on"});
  for (mqb::media_tower::Start* const s : {&here, &there}) {
    std::array<size_t, 2> free{g, 2 * g};
    s->place(free);
    CHECK(s->bytes()[0] == 0 && s->bytes()[1] != 0);
  }
  const size_t held = second.held_bytes();
  there.connect(devices);
  const auto away = there.open(cards);
  CHECK_EQ(second.held_bytes(), held);   // nothing of the tower lies in this process
  const auto own = here.open(cards);

  std::vector<std::string> texts;
  for (uint32_t i = 0; i < 12; ++i) texts.push_back("a file of the start " + std::string(i * 7, char('a' + i)));
  std::vector<std::thread> requests;
  for (uint32_t r = 0; r < 4; ++r)
    requests.emplace_back([&, r] {
      for (uint32_t i = 0; i < texts.size(); ++i) (void)encode(*away, texts[(i + 3 * r) % texts.size()]);
    });
  for (auto& r : requests) r.join();
  for (const std::string& t : texts) {
    const mqb::media_tower::Rows a = encode(*own, t), b = encode(*away, t);
    CHECK(*a.bf16 == *b.bf16 && a.digest == b.digest && a.grid.rows() == b.grid.rows());
  }
  CHECK_EQ(away->counts(mqb::media_tower::Kind::Image).files, uint64_t(texts.size()));   // each was sent once
  CHECK(thrown<std::invalid_argument>(*away, "fake:refuse").find("the file is refused") != std::string::npos);
  CHECK(thrown<std::invalid_argument>(*away, std::string(600, 'x')).find("over the largest") != std::string::npos);
  (void)thrown<std::bad_alloc>(*away, "fake:no memory");

  const pid_t daemon = child();
  CHECK(::kill(daemon, SIGKILL) == 0);
  ended(daemon);
  CHECK(*encode(*away, texts[0]).bf16 == *encode(*own, texts[0]).bf16);   // kept here, no daemon asked
  CHECK(*encode(*away, "after the daemon").bf16 == *encode(*own, "after the daemon").bf16);
  const pid_t replacement = child();
  CHECK(replacement != daemon);
  // a tower that fails for good takes the daemon with it: this request fails, the next has a new one
  CHECK(thrown<mqb::media_tower::Failed>(*away, "fake:fault").find("small image tower failed") != std::string::npos);
  ended(replacement);
  CHECK(*encode(*away, "and after it").bf16 == *encode(*own, "and after it").bf16);

  // a daemon of other bounds, named by its socket
  const std::string sock = "/tmp/b70-visiond-remote-" + std::to_string(::getpid()) + ".sock";
  const std::string binary = (std::filesystem::read_symlink("/proc/self/exe").parent_path() / "b70-visiond").string();
  const pid_t other = mqb::media_tower::remote::spawn_daemon({binary, "--socket", sock, "--model", dir, "--max-pixels", "80"});
  std::string why;
  for (int i = 0; i < 250; ++i) {
    mqb::media_tower::Start s(*family, served, {.vision = "on", .sidecar = sock});
    std::array<size_t, 1> free{g};
    s.place(free);
    try {
      s.connect(std::span(devices).first(1));
    } catch (const std::runtime_error& e) {
      why = e.what();
    }
    if (why.find("not answering") == std::string::npos) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  std::printf("%s\n", why.c_str());
  CHECK(why.find("--vision-sidecar: the daemon on " + sock) != std::string::npos);
  CHECK(why.find("takes image files from 0 to 80, 10 tokens at most; expected 0 to 512, 64 at most") != std::string::npos);
  CHECK(::kill(other, SIGTERM) == 0 && ::waitpid(other, nullptr, 0) == other);
  ::unlink(sock.c_str());

  std::printf("media_remote_test ok\n");
  return 0;
}
