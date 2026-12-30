#pragma once
// The tokenizer behind the server's interface, for every model.
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "mqb/chat/grammar.h"
#include "mqb/chat/tokenizer.h"
#include "server/memo_table.h"
#include "tokenizer/streamer.h"
#include "tokenizer/tokenizer.h"

struct TokAdapter : mqb::chat::TokIface {
  explicit TokAdapter(const std::string& json) : t(json), path_(json) {}

  std::vector<uint32_t> encode(std::string_view text) override { return t.encode(text, false); }
  // A chat's next prompt holds its last one but the end (the generation prompt, a reply's opening tags): a memo that
  // differs from the prompt in more than this is another chat's.
  static constexpr size_t kOwnTail = 256, kOwnPieces = 2;

  // A chat's next prompt keeps the ids of what it shares with its last one: the memo whose text starts as `text` does.
  std::vector<uint32_t> encode_prompt(std::string_view text) override {
    auto lease = memos.take(
        [&](const tok::Tokenizer::Memo& m) {
          const auto [a, b] = std::mismatch(m.text.begin(), m.text.end(), text.begin(), text.end());
          return size_t(a - m.text.begin());
        },
        [](const tok::Tokenizer::Memo& m, size_t shared) { return m.text.size() - shared <= kOwnTail; });
    if (lease) return t.encode_extending(text, *lease);
    tok::Tokenizer::Memo none;
    return t.encode_extending(text, none);
  }
  // The same for a prompt in pieces: the memo whose leading pieces are `pieces`' does.
  std::vector<uint32_t> encode_pieces(const std::vector<mqb::chat::PromptPiece>& pieces, bool reuse) override {
    if (!reuse) return mqb::chat::encode_pieces(t, pieces, nullptr);
    auto lease = piece_memos.take(
        [&](const mqb::chat::PieceMemo& m) {
          size_t n = 0;
          while (n < pieces.size() && n < m.pieces.size() && m.pieces[n].first == pieces[n]) ++n;
          return n;
        },
        [](const mqb::chat::PieceMemo& m, size_t shared) { return m.pieces.size() - shared <= kOwnPieces; });
    return mqb::chat::encode_pieces(t, pieces, lease ? &*lease : nullptr);
  }
  std::string decode(const std::vector<uint32_t>& ids) override { return t.decode(ids, false); }

  struct S : mqb::chat::StreamerIface {
    explicit S(const tok::Tokenizer& tokenizer) : st(tokenizer) {}

    std::string push(uint32_t id) override { return st.push(id); }
    std::string flush() override { return st.flush(); }

    tok::Streamer st;
  };

  std::unique_ptr<mqb::chat::StreamerIface> streamer() override { return std::make_unique<S>(t); }
  uint32_t vocab_used() override { return t.vocab_size(); }
  // structured output's token table: a byte-level tokenizer's pieces mapped back to their bytes, its added tokens
  // markers (mqb::chat::grammar::TokenTable::byte_level); a tekken.json's pieces are their bytes, its special ids
  // markers; null for any other tokenizer (the server reads decode()).
  std::shared_ptr<const mqb::chat::grammar::TokenTable> token_table() override {
    if (const uint32_t specials = t.leading_specials()) {
      std::vector<std::string> bytes(t.vocab_size());
      std::vector<uint8_t> marker(bytes.size(), 0);
      std::fill_n(marker.begin(), specials, uint8_t(1));
      for (uint32_t id = 0; id < bytes.size(); ++id) bytes[id] = t.id_to_token(id);
      return mqb::chat::grammar::TokenTable::make(std::move(bytes), std::move(marker));
    }
    std::ifstream in(path_);
    const nlohmann::json j = nlohmann::json::parse(in, nullptr, false);
    if (j.is_discarded()) return nullptr;
    return mqb::chat::grammar::TokenTable::byte_level(j, t.vocab_size(), [&](uint32_t id) { return t.id_to_token(id); });
  }

  tok::Tokenizer t;
  std::string path_;
  server::MemoTable<tok::Tokenizer::Memo> memos;     // the chats' last prompts
  server::MemoTable<mqb::chat::PieceMemo> piece_memos;   // the chats' last prompts in pieces
};
