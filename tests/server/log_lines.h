#pragma once
// What a server writes on stderr while this lives, by line. One at a time.
#include <fcntl.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>

#include "check.h"

class LogLines {
 public:
  LogLines() {
    const int file = ::mkstemp(path_);
    CHECK(file >= 0);
    std::fflush(stderr);
    old_ = ::dup(2);
    CHECK(old_ >= 0 && ::dup2(file, 2) == 2);
    ::close(file);
  }
  ~LogLines() {
    std::fflush(stderr);
    ::dup2(old_, 2);
    ::close(old_);
    ::unlink(path_);
  }
  LogLines(const LogLines&) = delete("one stderr");
  LogLines& operator=(const LogLines&) = delete("one stderr");
  // The first line that begins with `with`, waited for: a server logs a request behind its answer.
  std::string line(const std::string& with) const {
    for (int i = 0; i < 500; ++i) {
      std::ifstream in(path_);
      for (std::string l; std::getline(in, l) && !in.eof();)
        if (l.starts_with(with)) return l;
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    std::printf("no line of the log begins with '%s'\n", with.c_str());
    std::exit(1);
  }

 private:
  char path_[32] = "/tmp/log_lines.XXXXXX";
  int old_ = -1;
};
