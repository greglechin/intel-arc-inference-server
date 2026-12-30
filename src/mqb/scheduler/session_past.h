#pragma once
// Earlier sessions as a source of drafts (--session-lookup): where the request's text ends as one of the store's does,
// the ids that followed there. The store answers beside the rounds (mqb/speculation/sessions/session_store.h): a question is asked with
// the text as it stands, and its answer serves the rounds after it as long as the text goes on along it.
#include <algorithm>
#include <cstdint>
#include <optional>
#include <span>

#include "mqb/berghain/copy.h"
#include "mqb/berghain/prompt_lookup.h"
#include "mqb/speculation/sessions/session_store.h"

namespace mqb::scheduler {

class SessionPast final : public berghain::Past {
 public:
  explicit SessionPast(speculation::SessionStore::Client store) : store_(std::move(store)) {}
  std::span<const uint32_t> after(std::span<const uint32_t> text) override;

  // A stretch of an earlier session the text went along; its ids offered as far as the text went, and those it took.
  uint64_t entries = 0, drafted = 0, accepted = 0;

 private:
  speculation::SessionStore::Client store_;
  std::optional<speculation::SessionStore::Answer> run_;
  size_t asked_at_ = 0;        // the text's length at the last question
  size_t offered_at_ = 0, offered_ = 0;   // the last offer: the text's length then, and its ids
  bool ahead_ = false;
};

}  // namespace mqb::scheduler
