#pragma once
// The ids of a request so far as the sampler reads them: the distinct and the counted ones, where they stand among a
// reply's calls and messages (SeenIds), and what a message's header may hold (HeaderRules).
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mqb::chat {

// the distinct token ids of one request's prompt and output so far - what HF's repetition penalty
// is applied to. A bit set over the ids (a vocabulary is at most 2^20 ids) plus the list in insertion order.
class SeenIds {
 public:
  static constexpr uint32_t kMaxId = 1u << 20;
  void add(uint32_t id) {
    if (id >= kMaxId) throw std::out_of_range("SeenIds: id " + std::to_string(id) + " is outside the vocabulary");
    if (bits_.size() <= id / 64) bits_.resize(id / 64 + 1, 0);
    const uint64_t bit = uint64_t(1) << (id % 64);
    if ((bits_[id / 64] & bit) != 0) return;
    bits_[id / 64] |= bit;
    list_.push_back(id);
  }
  bool contains(uint32_t id) const { return id / 64 < bits_.size() && (bits_[id / 64] >> (id % 64) & 1) != 0; }
  const std::vector<uint32_t>& distinct() const { return list_; }
  // An id the request generated: seen, and counted for the presence and frequency penalties (which, as in vLLM, cover
  // the generated ids only - the prompt's go through add()). One map update per id, never a rescan of the output.
  void add_output(uint32_t id) {
    add(id);
    ++counts_[id];
    if (calls_exempt_ && !call_step(id, call_)) ++outside_[id];
  }
  // The server-side penalties (Sampling::presence_exempt / frequency_exempt): they count the ids outside a tool-call
  // block (`open` .. `close`, the markers included) and leave a row inside one alone - a call's JSON or XML
  // legitimately repeats its keys and names. output_counts() still counts every generated id (a client's penalty).
  void exempt_calls(uint32_t open, uint32_t close) {
    calls_exempt_ = true;
    call_open_ = open;
    call_close_ = close;
  }
  // The same for a format whose call is a message to a tool with no marker of its own: a message's
  // header - the ids from `start` to `message`, both included - is exempt whoever it names, and so is the body up to
  // the id that ends it (`ends`, included) unless the header's ids are one of `plain` (the headers of the reasoning,
  // the commentary and the answer, with and without the role the prompt may have written already). The markers of a
  // call are plain text there, written again in every call. `header_open`: the output starts inside a header.
  struct CallMessages {
    uint32_t start = 0, message = 0;
    std::vector<uint32_t> ends;
    std::vector<std::vector<uint32_t>> plain;
  };
  void exempt_call_messages(const CallMessages* marks, bool header_open) {
    calls_exempt_ = true;
    messages_ = marks;
    call_.header = header_open;
  }
  bool reads_messages() const { return messages_ != nullptr; }
  bool calls_exempt() const { return calls_exempt_; }
  // Where the ids so far end: inside a block, and (messages) inside a header with its ids.
  struct CallState {
    bool in_call = false, header = false;
    bool called = false;   // (messages) a message to a tool has ended
    bool opened = false;   // (messages) the header was opened by an id of the output, so its role is still to come
    std::vector<uint32_t> ids;
    bool exempt() const { return in_call || header; }   // the row after them is not penalised
  };
  const CallState& call_state() const { return call_; }
  // One id after the ones before it (`at`: where those end, updated): true when the id is exempt - a
  // marker or inside a block.
  bool call_step(uint32_t id, CallState& at) const {
    if (messages_) {
      if (id == messages_->start) {
        at.header = at.opened = true;
        at.in_call = false;
        at.ids.clear();
        return true;
      }
      if (at.header) {
        if (id == messages_->message) {
          at.header = false;
          at.in_call = std::ranges::find(messages_->plain, at.ids) == messages_->plain.end();
          at.ids.clear();
        } else if (at.ids.size() < kHeaderIds) {
          at.ids.push_back(id);
        }
        return true;
      }
      if (std::ranges::find(messages_->ends, id) == messages_->ends.end()) return at.in_call;
      at.called = at.called || at.in_call;
      at.in_call = false;
      return true;
    }
    if (id == call_open_) {
      at.in_call = true;
      return true;
    }
    if (id == call_close_) {
      at.in_call = false;
      return true;
    }
    return at.in_call;
  }
  uint32_t output_count(uint32_t id) const {
    const auto it = counts_.find(id);
    return it == counts_.end() ? 0 : it->second;
  }
  const std::unordered_map<uint32_t, uint32_t>& output_counts() const { return counts_; }
  // With exempt_calls: the generated ids outside a tool-call block.
  const std::unordered_map<uint32_t, uint32_t>& outside_counts() const { return outside_; }

 private:
  std::vector<uint64_t> bits_;
  std::vector<uint32_t> list_;
  std::unordered_map<uint32_t, uint32_t> counts_, outside_;
  bool calls_exempt_ = false;
  CallState call_;
  uint32_t call_open_ = 0, call_close_ = 0;
  const CallMessages* messages_ = nullptr;

 public:
  static constexpr size_t kHeaderIds = 64;   // a header longer than any plain one names a tool
};

// A format whose calls are messages to a tool: what a row may write by where it stands among the messages (SeenIds::CallState after the
// request's ids and the row's tail), so nothing is refused inside a message's body, a tool call's arguments included.
//   no_self       no reasoning message: thinking off with tools to call, or the server closed the reasoning.
//   call_first    tool_choice required: until a message to a tool has ended, no id that ends the turn outside such
//                 a message and no message to the user.
// Under either, a header holds only what the template writes there: the role where the prompt did not write it, then
// " to=" and a recipient the case allows - a tool of the request, commentary, self unless no_self, user unless a call
// must come first - and <|message|> after a whole one. `nodes` is that list as a tree over ids, every way the
// tokenizer writes each header in whole tokens: a row inside a header may write only an id that stays on a branch
// to an allowed recipient, so no other separator, spelling or recipient can be written, and a header that is not on
// the tree cannot close. A tool whose name begins with a recipient's ("self_check") shares its branch: the id stays
// and only the close after the bare recipient is refused. Without either flag a header is free.
// The server sets no_self where it writes ids itself (a close of the reasoning), so every row of one speculative
// step reads the same rules.
struct HeaderRules {
  enum : uint8_t { kTool = 1, kCommentary = 2, kSelf = 4, kUser = 8 };
  struct Node {
    uint8_t leads = 0;    // the recipients a header through this node may name
    uint8_t closes = 0;   // the recipients whose header ends here
    std::vector<std::pair<uint32_t, uint32_t>> next;   // an id, and the node after it
  };
  std::vector<Node> nodes;   // nodes[0]: a header after its role
  // a text's one id, where one id writes exactly it: what the tree is built from, kept by the server across requests
  // and read under the tokenizer's lock
  std::shared_ptr<std::map<std::string, std::optional<uint32_t>>> tokens;
  bool no_self = false;
  bool call_first = false;
  std::vector<uint32_t> role;   // the ids of "assistant", which open a header the prompt did not open
  uint32_t message = 0;         // <|message|>
  std::vector<uint32_t> ends;   // the ids that end the turn

  // The row after the ids of `seen` and `tail`: true when it may write only the ids of `only`; the ids it may not
  // write are appended to `banned` either way.
  bool row(const SeenIds& seen, std::span<const uint32_t> tail, std::vector<uint32_t>& banned,
           std::vector<uint32_t>& only) const {
    SeenIds::CallState at = seen.call_state();
    for (uint32_t id : tail) seen.call_step(id, at);
    const bool first = call_first && !at.called;
    if (first && !at.in_call) banned.insert(banned.end(), ends.begin(), ends.end());
    if (!at.header || !(first || no_self)) return false;
    const uint8_t allowed = kTool | kCommentary | (no_self ? 0 : kSelf) | (first ? 0 : kUser);
    std::span<const uint32_t> h(at.ids);
    bool on = !nodes.empty() && h.size() < SeenIds::kHeaderIds;
    if (at.opened) {   // the role first
      const size_t n = std::min(h.size(), role.size());
      on = on && std::equal(h.begin(), h.begin() + n, role.begin());
      if (on && n < role.size()) {
        only.push_back(role[n]);
        return true;
      }
      h = h.subspan(n);
    }
    uint32_t node = 0;
    for (size_t i = 0; on && i < h.size(); ++i) {
      const auto it = std::ranges::find(nodes[node].next, h[i], &std::pair<uint32_t, uint32_t>::first);
      on = it != nodes[node].next.end();
      if (on) node = it->second;
    }
    if (on) {
      for (const auto& [id, to] : nodes[node].next)
        if (nodes[to].leads & allowed) only.push_back(id);
      if (nodes[node].closes & allowed) only.push_back(message);
    }
    if (!only.empty()) return true;
    banned.push_back(message);   // a header that is not the template's does not close
    return false;
  }
};

}  // namespace mqb::chat
