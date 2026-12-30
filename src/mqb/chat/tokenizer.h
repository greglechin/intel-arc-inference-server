#pragma once
// What the chat code asks of a tokenizer and of a checkpoint's chat template, and a prompt built in pieces.
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

namespace mqb::chat {

namespace grammar {
struct TokenTable;
}

struct StreamerIface {
  virtual ~StreamerIface() = default;
  virtual std::string push(uint32_t id) = 0;
  virtual std::string flush() = 0;
};

// One piece of a prompt a chat format builds in pieces : `special` pieces are the format's
// own markers, encoded with the added tokens matched; the others are message data, encoded as plain text.
struct PromptPiece {
  std::string text;
  bool special = false;
  // Not empty: the piece's ids as they are, not encoded (a thinking block restored from the ids the model wrote).
  std::vector<uint32_t> ids{};
  bool operator==(const PromptPiece&) const = default;
};

// Called from several threads at once: the requests' prompts are encoded beside each other, and a running request
// decodes and streams meanwhile.
struct TokIface {
  virtual ~TokIface() = default;
  virtual std::vector<uint32_t> encode(std::string_view text) = 0;
  // A prompt in pieces: each piece encoded on its own and the ids joined. `reuse`: a request's prompt - the ids of
  // its chat's previous prompt's leading pieces that are unchanged are kept.
  virtual std::vector<uint32_t> encode_pieces(const std::vector<PromptPiece>& pieces, bool reuse) {
    (void)pieces;
    (void)reuse;
    throw std::logic_error("this tokenizer cannot encode a prompt in pieces");
  }
  // A request's prompt: encode(text), which may reuse the ids of its chat's previous prompt's shared start
  // (tok::Tokenizer::encode_extending).
  virtual std::vector<uint32_t> encode_prompt(std::string_view text) { return encode(text); }
  virtual std::string decode(const std::vector<uint32_t>& ids) = 0;
  virtual std::unique_ptr<StreamerIface> streamer() = 0;
  virtual uint32_t vocab_used() = 0;
  // Every id's bytes and which ids are added tokens (structured output's grammar, mqb/chat/grammar.h). Null (the
  // default): the server reads each id's text through decode().
  virtual std::shared_ptr<const grammar::TokenTable> token_table() { return nullptr; }
};

struct TemplateIface {
  virtual ~TemplateIface() = default;
  // `messages` and `tools` in the request's own key order (ordered_json): the template prints tools with tojson and
  // arguments with `| items`, so the order is part of the prompt - transformers' and vLLM's (Python dicts) keep it.
  virtual std::string render(const nlohmann::ordered_json& messages, const nlohmann::ordered_json& tools,
                             bool enable_thinking) = 0;
  // with the request's chat_template_kwargs as template variables beside
  // enable_thinking. The default ignores them.
  virtual std::string render_with_kwargs(const nlohmann::ordered_json& messages, const nlohmann::ordered_json& tools,
                                         bool enable_thinking, const nlohmann::json& kwargs) {
    (void)kwargs;
    return render(messages, tools, enable_thinking);
  }
};

// The ids of a prompt in pieces: each special piece through tok.encode(text, false) (the added tokens matched), each
// other through tok.encode_plain(text), joined. With `memo` (the requests' prompts, one at a time), the ids of the
// previous prompt's leading pieces that are unchanged are kept, and the memo then holds this prompt's.
struct PieceMemo {
  std::vector<std::pair<PromptPiece, std::vector<uint32_t>>> pieces;
};
template <class Tok>
std::vector<uint32_t> encode_pieces(const Tok& tok, const std::vector<PromptPiece>& pieces, PieceMemo* memo) {
  std::vector<uint32_t> ids;
  size_t kept = 0;
  if (memo) {
    while (kept < pieces.size() && kept < memo->pieces.size() && memo->pieces[kept].first == pieces[kept]) {
      ids.insert(ids.end(), memo->pieces[kept].second.begin(), memo->pieces[kept].second.end());
      ++kept;
    }
    memo->pieces.resize(kept);
  }
  for (size_t i = kept; i < pieces.size(); ++i) {
    std::vector<uint32_t> piece = !pieces[i].ids.empty() ? pieces[i].ids
                                  : pieces[i].special    ? tok.encode(pieces[i].text, false)
                                                         : tok.encode_plain(pieces[i].text);
    ids.insert(ids.end(), piece.begin(), piece.end());
    if (memo) memo->pieces.emplace_back(pieces[i], std::move(piece));
  }
  return ids;
}

}  // namespace mqb::chat
