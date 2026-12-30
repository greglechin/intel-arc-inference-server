#include "mqb/loader/cache.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>

#include "common/word_sum.h"

namespace mqb::loader {
namespace {

namespace fs = std::filesystem;
constexpr int kFormat = 1;   // of the entry's files
constexpr size_t kPage = 4096, kBlock = size_t(8) << 20, kSpare = size_t(10) << 30;

// `org--name` of a hub snapshot (models--org--name/snapshots/<revision>), else the folder's own name.
std::string checkpoint_name(const std::string& dir) {
  fs::path p = fs::path(dir).lexically_normal();
  if (p.filename().empty()) p = p.parent_path();
  const std::string repo = p.parent_path().parent_path().filename().string();
  if (p.parent_path().filename() == "snapshots" && repo.starts_with("models--")) return repo.substr(8);
  return p.filename().string();
}
std::string text_of(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  std::stringstream s;
  s << f.rdbuf();
  return s.str();
}
[[noreturn]] void fail(const std::string& path, const char* what) {
  throw std::runtime_error("--weights-cache: " + std::string(what) + " " + path + ": " + std::strerror(errno));
}

}  // namespace

Cache::Cache(const std::string& dir, std::span<Table* const> cards) {
  if (dir.empty()) return;
  const std::string& snapshot = cards[0]->checkpoint().dir();
  std::string key = std::format("format {}\nsnapshot {}\n", kFormat, snapshot);
  std::vector<std::string> of;
  for (const std::string& name : cards[0]->checkpoint().files().file_names()) {
    struct stat st{};
    if (::stat((snapshot + name).c_str(), &st) != 0) fail(snapshot + name, "cannot stat");
    of.push_back(std::format("file {} {} {}\n", name, st.st_size, st.st_mtim.tv_sec));
  }
  std::ranges::sort(of);
  for (const std::string& f : of) key += f;
  std::vector<size_t> size;
  for (const Table* t : cards) {
    key += std::format("card {}\n", size.size());
    size_t end = 0;
    auto& places = places_.emplace_back();
    for (const Fill& f : t->fills()) {
      key += f.key();
      if (f.made) continue;
      Planes& at = places[&f];
      for (size_t p = 0; p < 3; ++p) at[p] = std::exchange(end, (end + f.bytes[p] * f.items + kPage - 1) / kPage * kPage);
    }
    size.push_back(end);
    bytes_ += end;
  }
  const std::string name = std::format("{}-{}", checkpoint_name(snapshot), cards.size());
  const fs::path path = fs::path(dir) / std::format("{}-{:016x}", name, common::word_sum(key.data(), key.size()));
  hit_ = fs::exists(path / "complete") && text_of(path / "key.txt") == key;
  for (size_t r = 0; hit_ && r < size.size(); ++r) {
    std::error_code none;
    hit_ = fs::file_size(path / std::format("card-{}.bin", r), none) == size[r] && !none;
  }
  const bool shares = std::ranges::any_of(cards, [](Table* t) { return std::ranges::any_of(t->slots(), &Slot::filled); });
  if (!hit_ && shares) {
    note_ = "not written: another copy holds a part of the buffers";
    return;
  }
  if (!hit_) {
    fs::create_directories(dir);
    for (const fs::directory_entry& e : fs::directory_iterator(dir)) {   // one entry a checkpoint and number of cards
      const std::string n = e.path().filename().string();
      if (e.is_directory() && n.size() == name.size() + 17 && n.starts_with(name + "-") && fs::exists(e.path() / "key.txt"))
        fs::remove_all(e.path());
    }
    if (const size_t free = fs::space(dir).available; free < bytes_ + kSpare) {
      note_ = std::format("not written: {} has {:.1f} GB free, the buffers take {:.1f} GB and 10 GB stay free", dir, free / 1e9,
                          bytes_ / 1e9);
      return;
    }
    fs::create_directories(path);
    std::ofstream(path / "key.txt", std::ios::binary) << key;
  }
  path_ = path.string();
  for (size_t r = 0; r < size.size(); ++r) {
    const std::string file = path / std::format("card-{}.bin", r);
    int fd = -1;
    if (hit_) {
      fd = ::open(file.c_str(), O_RDONLY | O_DIRECT);
      if (fd < 0) fd = ::open(file.c_str(), O_RDONLY);   // a file system that refuses direct reads
    } else {
      fd = ::open(file.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
      if (fd >= 0 && ::ftruncate(fd, off_t(size[r])) != 0) fail(file, "cannot size");
    }
    if (fd < 0) fail(file, "cannot open");
    files_.push_back(fd);
  }
}
Cache::~Cache() {
  for (const int fd : files_) ::close(fd);
}

void Cache::write(uint32_t card, const Fill& f, uint32_t plane, size_t at, const void* from, size_t bytes) {
  if (!writes() || bytes == 0) return;
  at += places_[card].at(&f)[plane];
  for (size_t done = 0; done < bytes;) {
    const ssize_t n = ::pwrite(files_[card], static_cast<const uint8_t*>(from) + done, bytes - done, off_t(at + done));
    if (n <= 0) fail(path_, "cannot write");
    done += size_t(n);
  }
}

void Cache::read(uint32_t card, const Fill& f, uint32_t plane, size_t at, void* to, size_t bytes) const {
  // through a page-aligned buffer: a direct read takes whole pages, and none into the driver's pinned memory
  static thread_local const std::unique_ptr<uint8_t, decltype(&std::free)> buf(
      static_cast<uint8_t*>(std::aligned_alloc(kPage, kBlock)), &std::free);
  at += places_[card].at(&f)[plane];
  const size_t end = at + bytes;
  for (size_t from = at / kPage * kPage; from < end;) {
    const size_t want = std::min(kBlock, (end - from + kPage - 1) / kPage * kPage);
    const ssize_t n = ::pread(files_[card], buf.get(), want, off_t(from));
    const size_t lo = std::max(from, at), hi = std::min(from + want, end);
    if (n < 0 || from + size_t(n) < hi) fail(path_, "is shorter than its key says (remove the entry's folder):");
    std::memcpy(static_cast<uint8_t*>(to) + (lo - at), buf.get() + (lo - from), hi - lo);
    from += want;
  }
}

void Cache::finish() {
  if (!writes()) return;
  for (const int fd : files_) {
    if (::fdatasync(fd) != 0) fail(path_, "cannot write");
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
  }
  std::ofstream f(fs::path(path_) / "complete", std::ios::binary);
  f << "complete\n";
  if (!f) fail(path_, "cannot write");
}

}  // namespace mqb::loader
