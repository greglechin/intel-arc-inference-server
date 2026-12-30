// b70-lookup - the session store of one model: show it, name work trees for it, rebuild it, forget it.
//
//   b70-lookup <model> [status|add-tree DIR|drop-tree DIR|rebuild|forget]
//
// <model> resolves as b70-serve's model argument (a snapshot directory or an <org>/<name> repo id); the store
// directory is the one --session-record records into for that model's vocabulary.
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <print>
#include <string>

#include "mqb/loader/snapshot.h"
#include "mqb/loader/snapshot_layout.h"
#include "mqb/speculation/sessions/session_record.h"
#include "mqb/speculation/sessions/session_store_build.h"
#include "tokenizer/tokenizer.h"

namespace {

std::string day_date(uint32_t day) {
  const std::time_t t = std::time_t(day) * 86400;
  std::tm tm{};
  gmtime_r(&t, &tm);
  char buf[32];
  std::snprintf(buf, sizeof buf, "%04d-%02d-%02d", tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday);
  return buf;
}

void usage() {
  std::print(stderr, "usage: b70-lookup <model> [status|add-tree DIR|drop-tree DIR|rebuild|forget]\n");
}

int status(const std::string& dir) {
  const mqb::speculation::SessionStoreStatus s = mqb::speculation::session_store_status(dir);
  std::print(stderr, "session store: {} (vocabulary {})\n", dir, dir.substr(dir.size() - 17, 16));
  std::print(stderr, "recordings: {:d} sessions, {:d} ids, {:.1f} MB (days {} .. {})\n", s.sessions,
             s.recording_ids, s.recording_bytes / 1e6, day_date(s.oldest_day), day_date(s.newest_day));
  if (s.trees.empty()) {
    std::print(stderr, "trees: none\n");
  } else {
    std::print(stderr, "trees:\n");
    for (const auto& t : s.trees) std::print(stderr, "  {}\n", t);
  }
  if (s.has_store) {
    std::print(stderr, "store: {:d} ids, {:.1f} MB, k {:d}, built {} ({:d} documents, {:d} dropped entries)\n",
               s.store.id_words, s.store_bytes / 1e6, s.store.k, day_date(s.store.build_day), s.store.docs,
               s.store.dropped);
  } else {
    std::print(stderr, "store: no store yet - it is built by rebuild (or by the server when it is idle)\n");
  }
  std::print(stderr, "{}\n", s.lock_held ? "a server holds this directory" : "no server holds this directory");
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || argc > 4) {
    usage();
    return 2;
  }
  const std::string model = argv[1];
  const std::string cmd = argc >= 3 ? argv[2] : "status";
  try {
    const std::string snap = mqb::loader::resolve_snapshot(model);
    const std::string vid = mqb::speculation::SessionRecord::vocab_id(mqb::loader::tokenizer_file(snap));
    const std::string dir = mqb::speculation::SessionRecord::store_dir(vid);
    if (cmd == "status") return status(dir);
    if (cmd == "add-tree" && argc == 4) {
      const mqb::speculation::SessionDirectory directory(vid, "b70-lookup add-tree");
      mqb::speculation::store_add_tree(dir, argv[3]);
      std::print(stderr, "named tree {}\n", argv[3]);
      return 0;
    }
    if (cmd == "drop-tree" && argc == 4) {
      mqb::speculation::store_drop_tree(dir, argv[3]);
      std::print(stderr, "dropped tree {}\n", argv[3]);
      return 0;
    }
    if (cmd == "rebuild") {
      uint32_t k = 12;
      const mqb::speculation::SessionStoreStatus before = mqb::speculation::session_store_status(dir);
      if (before.has_store) k = before.store.k;
      tok::Tokenizer tok(mqb::loader::tokenizer_file(snap));
      const mqb::speculation::SessionStoreStats s =
          mqb::speculation::session_store_build(dir, k, [&tok](const std::string& text) { return tok.encode(text, false, /*replace_invalid_utf8=*/true); });
      std::print(stderr, "built {}: {:d} ids, {:d} buckets, k {:d}, {:d} documents, {:d} dropped entries\n",
                 dir + "store.ngs", s.id_words, s.bucket_count, s.k, s.docs, s.dropped);
      return 0;
    }
    if (cmd == "forget") {
      mqb::speculation::store_forget(dir);
      std::print(stderr, "forgot {}\n", dir);
      return 0;
    }
    usage();
    return 2;
  } catch (const std::exception& error) {
    std::print(stderr, "b70-lookup: {}\n", error.what());
    return 1;
  }
}
