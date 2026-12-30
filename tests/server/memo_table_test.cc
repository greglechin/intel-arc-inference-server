// server::MemoTable: a chat's next prompt goes on in its own memo, another chat with the same start begins from a copy
// and leaves the first chat's memo as it was, the memo used longest ago is the one replaced, a memo in use is not
// handed out twice, and each case is counted.
#include <cstdio>
#include <string>
#include <utility>

#include "check.h"
#include "server/memo_table.h"

namespace {

using Table = server::MemoTable<std::string>;

// the memo for `text` as the tokenizer adapter asks for it: shared leading bytes; the chat's own memo differs from
// its next prompt in its last bytes at most
Table::Lease take(Table& t, const std::string& text) {
  return t.take(
      [&](const std::string& m) {
        size_t n = 0;
        while (n < m.size() && n < text.size() && m[n] == text[n]) ++n;
        return n;
      },
      [](const std::string& m, size_t shared) { return m.size() - shared <= 16; });
}
// one prompt: what the memo held when it was handed out, then the memo holds the prompt
std::string prompt(Table& t, const std::string& text) {
  Table::Lease lease = take(t, text);
  CHECK(bool(lease));
  std::string before = *lease;
  *lease = text;
  return before;
}

}  // namespace

int main() {
  const std::string system(400, 's');
  {   // two chats with one system prompt, turn by turn
    Table t(4);
    const std::string a1 = system + std::string(600, 'a'), b1 = system + std::string(600, 'b');
    CHECK_EQ(prompt(t, a1), std::string());      // nothing yet
    CHECK_EQ(prompt(t, b1), a1);                 // a copy of chat A's: the system prompt's ids are kept
    CHECK_EQ(prompt(t, a1 + "a2"), a1);          // chat A's own, untouched by chat B
    CHECK_EQ(prompt(t, b1 + "b2"), b1);
    CHECK_EQ(t.misses(), 1u);
    CHECK_EQ(t.copies(), 1u);
    CHECK_EQ(t.hits(), 2u);
    // a prompt that keeps only a memo's start (another chat, or a history rewritten) begins from a copy and the memo
    // stays
    CHECK_EQ(prompt(t, system.substr(0, 100) + "other"), a1 + "a2");
    CHECK_EQ(t.copies(), 2u);
    CHECK_EQ(prompt(t, a1 + "a2" + "a3"), a1 + "a2");
    CHECK_EQ(t.hits(), 3u);
  }
  {   // more chats than memos: the one used longest ago is replaced
    Table t(2);
    prompt(t, "alpha 1");
    prompt(t, "beta 1");
    prompt(t, "alpha 1 and 2");                           // chat alpha is the newer now
    CHECK_EQ(prompt(t, "gamma 1"), std::string());        // takes chat beta's memo, cleared
    CHECK_EQ(prompt(t, "alpha 1 and 2 and 3"), std::string("alpha 1 and 2"));
    CHECK_EQ(prompt(t, "beta 1 and 2"), std::string());   // chat beta's is gone
    CHECK_EQ(t.misses(), 4u);
    CHECK_EQ(t.hits(), 2u);
  }
  {   // a memo in use is not handed out again; with every memo in use the caller gets none
    Table t(2);
    prompt(t, "chat 1");
    {
      Table::Lease a = take(t, "chat 1 turn 2");
      CHECK(bool(a));
      CHECK_EQ(*a, std::string("chat 1"));
      Table::Lease b = take(t, "chat 1 turn 2");   // the same chat again while its memo is in use: the other memo
      CHECK(bool(b));
      CHECK_EQ(*b, std::string());
      Table::Lease c = take(t, "chat 1 turn 2");
      CHECK(!bool(c));
    }
    Table::Lease again = take(t, "chat 1 turn 2");   // both are free again
    CHECK(bool(again));
    CHECK_EQ(*again, std::string("chat 1"));
  }
  std::printf("memo_table_test: ok\n");
  return 0;
}
