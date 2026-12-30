#include "mqb/chat/opener.h"

namespace mqb::chat {

void ToolOpener::push(std::string_view piece) {
  if (state_ == State::Open) {
    buf_.append(piece);
    const std::string& open = opening_.think_open;
    const size_t lead = buf_.find_first_not_of(" \t\r\n");
    const std::string_view text = lead == std::string::npos ? std::string_view() : std::string_view(buf_).substr(lead);
    if (text.size() < open.size() && open.starts_with(text)) return;
    if (!text.starts_with(open)) {
      format_.answered(text, opening_);
      state_ = opening_.call.empty() ? State::Done : State::Due;
      return;
    }
    buf_.erase(0, lead + open.size());
    state_ = State::Think;
    piece = {};
  }
  if (state_ != State::Think) return;
  buf_.append(piece);
  const std::string& close = opening_.think_close;
  const size_t at = buf_.find(close);
  if (at == std::string::npos) {
    if (buf_.size() > close.size()) buf_.erase(0, buf_.size() - close.size());
    return;
  }
  format_.reasoned(std::string_view(buf_).substr(at + close.size()), opening_);
  state_ = State::Due;
}

std::string ToolOpener::take() {
  state_ = State::Done;
  buf_.clear();
  return opening_.prefix + opening_.call;
}

}  // namespace mqb::chat
