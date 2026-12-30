#pragma once
// A copy of the small test family (small_family.h) that asks what a card engine asks and nothing more, for the tests of
// the family itself and of the parts that meet it before a card engine does: it lays out the crossings, records the
// lists between the copies of their words, submits a step on every card, joins the best ids, lets Keep lists ride in
// front, moves a chat through its pieces. Every wait is bounded and a CHECK.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/fence.h"
#include "l0/memory.h"
#include "l0/queue.h"
#include "l0/sync_event.h"
#include "l0/ze_null.h"
#include "model/registry.h"
#include "model/small_family/small_family.h"
#include "mqb/fiber/ubers_meer_mailbox.h"
#include "mqb/mnemosyne/mqb_copier.h"
#include "mqb/speculation/speculation_engine.h"

namespace small {
using model::FamilyCard;
using model::Kept;
using model::ListKey;
using model::ListRole;
using model::ListRow;
using model::StepRun;
using mqb::fiber::UbersMeerFiber;
constexpr uint64_t kSecond = 1'000'000'000;
constexpr uint32_t kRequests = 4, kPages = 40;   // what the tests ask a copy to hold

struct Chat {
  uint32_t request = 0;
  std::vector<uint32_t> text{};   // the ids read so far, and the pending one behind them
  std::vector<uint32_t> pages{};
  uint32_t pos() const { return uint32_t(text.size()) - 1; }
};

class Copy {
 public:
  Copy(std::span<l0::Context* const> cards, const model::ModelFamily& family, const model::CopyAsk& ask) {
    const uint32_t n = uint32_t(cards.size());
    const model::CrossingAsk crossings = family.crossings(ask, n);
    CHECK_EQ(crossings.landings.empty(), n == 1);
    std::vector<UbersMeerFiber::Box> boxes;
    for (const model::LandingAsk& l : crossings.landings)
      boxes.push_back({"small", l.rows, l.turns * l.rows * l.row_bytes, l.counter_bytes, l.own_bytes});
    mail_ = std::make_unique<UbersMeerFiber::Mailbox>(cards, boxes);
    if (crossings.events)
      events_ = std::make_unique<l0::SyncEventPool>(
          *cards[0], std::vector<const l0::Context*>(cards.begin(), cards.end()), crossings.events);
    std::vector<void*> events;
    for (uint32_t i = 0; i < crossings.events; ++i) events.push_back(events_->handle(i));
    std::vector<std::vector<UbersMeerFiber::Mailbox::Ends>> ends(n);
    std::vector<std::vector<model::CardSeat::Landing>> landings(n);
    std::vector<model::CardSeat> seats;
    for (uint32_t r = 0; r < n; ++r) {
      for (uint32_t b = 0; b < boxes.size(); ++b) ends[r].push_back(mail_->at(r, b));
      for (uint32_t b = 0; b < boxes.size(); ++b) {
        const UbersMeerFiber::Mailbox::Ends& e = ends[r][b];
        landings[r].push_back({e.out, e.in, e.send_ctr, e.take_ctr, e.own, e.state, boxes[b].rows, e.limit});
      }
      seats.push_back({.rank = r, .cards = n, .landings = landings[r], .events = events});
    }
    std::vector<std::unique_ptr<FamilyCard>> shares = family.cards(cards, {}, ask, seats);
    CHECK_EQ(shares.size(), size_t(n));
    for (uint32_t r = 0; r < n; ++r) {
      Card c{.family = std::move(shares[r]), .ctx = cards[r]};
      c.queue = std::make_unique<l0::Queue>(*cards[r]);
      c.fence = std::make_unique<l0::Fence>(*c.queue);
      c.copies = std::make_unique<l0::CmdList>(l0::CmdList::immediate_copy(*cards[r]));
      cards_.push_back(std::move(c));
    }
    for (uint32_t q = 0; q < ask.requests; ++q) reset(q);
  }

  FamilyCard& card(uint32_t r) { return *cards_[r].family; }
  uint32_t cards() const { return uint32_t(cards_.size()); }

  void reset(uint32_t request) {
    std::vector<uint8_t> zeros(card(0).state_bytes());
    move(request, 0, true, zeros);
    for (Card& c : cards_) c.family->placed(request, 0, 0);
  }
  void pages(const Chat& chat) {
    for (Card& c : cards_) {
      const model::PageTable t = c.family->page_table();
      std::ranges::copy(chat.pages, t.host + chat.request * t.entries);
      c.copies->copy(static_cast<uint32_t*>(t.card) + chat.request * t.entries, t.host + chat.request * t.entries,
                     4 * size_t(t.entries));
    }
  }

  // The best id behind every row of the list, as the cards agree on it.
  std::vector<uint32_t> step(ListKey key, std::span<const StepRun> runs) {
    uint32_t reach = 0;
    for (const StepRun& r : runs) reach = std::max(reach, r.pos + uint32_t(r.ids.size()));
    std::vector<ListKey> keys;
    for (Card& c : cards_) {
      make(c, key, reach);
      ListKey k = key;
      k.variant = c.family->set_step(key, runs);
      make(c, k, reach);
      keys.push_back(k);
    }
    for (uint32_t r = 0; r < cards(); ++r) CHECK(keys[r] == keys[0]);
    ride();
    run(keys[0]);
    for (Card& c : cards_) c.family->stepped(key, true);
    const ListRow& row = card(0).lists()[key.list];
    std::vector<uint32_t> best;
    for (uint32_t i = 0; i < (row.bound ? key.n : 1); ++i)
      for (const std::vector<uint32_t>& ids : joined(key, i)) best.push_back(ids[0]);
    CHECK_EQ(best.size(), size_t(row.rows));
    return best;
  }
  // The best ids of the last step's rows, from the list that rides behind it.
  std::vector<std::vector<uint32_t>> best(uint32_t rows) {
    const std::span<const ListRow> lists = card(0).lists();
    const auto at = std::ranges::find_if(
        lists, [&](const ListRow& l) { return l.role == ListRole::Best && l.rows == rows; });
    CHECK(at != lists.end());
    const ListKey key{.list = uint32_t(at - lists.begin())};
    for (Card& c : cards_) make(c, key, 0);
    run(key);
    return joined(key, 0);
  }
  // A row's logits over the whole vocabulary.
  std::vector<float> logits(const ListKey& key, uint32_t row) {
    std::vector<float> out;
    for (Card& c : cards_) {
      const model::StepRows s = c.family->step_rows(key, 0);
      std::vector<float> part(s.logits_row / 4);
      c.copies->copy(part.data(), static_cast<const uint8_t*>(s.logits) + row * s.logits_row, s.logits_row);
      out.insert(out.end(), part.begin(), part.end());
    }
    return out;
  }
  void keep(std::span<const Kept> kept) {
    std::vector<ListKey> first;
    for (Card& c : cards_) {
      std::vector<ListKey> run;
      c.family->keep(kept, run);
      if (&c == &cards_[0]) first = run;
      CHECK(run == first);
      for (const ListKey& k : run) make(c, k, 0);
    }
    for (const ListKey& k : first)
      if (std::ranges::find(front_, k) == front_.end()) front_.push_back(k);
  }
  void settle(uint32_t request) {
    ride();
    for (Card& c : cards_) CHECK_EQ(c.family->settled(request), card(0).settled(request));
    if (card(0).settled(request)) return;
    const std::span<const ListRow> lists = card(0).lists();
    const auto at = std::ranges::find(lists, ListRole::Settle, &ListRow::role);
    CHECK(at != lists.end());
    const ListKey key{.list = uint32_t(at - lists.begin()), .n = 1, .requests = {uint8_t(request)}};
    const std::array none{StepRun{.request = request}};
    for (Card& c : cards_) {
      make(c, key, 0);
      c.family->set_step(key, none);
    }
    run(key);
    for (Card& c : cards_) c.family->stepped(key, true);
    CHECK(card(0).settled(request));
  }

  struct Image {
    std::vector<uint8_t> state, kv;
  };
  // The chat where it stands; `snapshot`: where its text ends, as the last prompt call kept it there.
  Image save(const Chat& chat, bool snapshot = false) {
    if (!snapshot) settle(chat.request);
    Image image{std::vector<uint8_t>(card(0).state_bytes()), std::vector<uint8_t>(chat.pos() * card(0).kv_row_bytes())};
    move(chat.request, chat.pos(), false, image.state, snapshot);
    rows(chat, false, image.kv);
    for (Card& c : cards_) c.family->saved(chat.request, chat.pos(), image.state);
    return image;
  }
  void load(const Chat& chat, Image& image) {
    ride();
    pages(chat);
    move(chat.request, chat.pos(), true, image.state);
    rows(chat, true, image.kv);
    for (Card& c : cards_) {
      c.family->restored(chat.request, chat.pos(), image.state);
      c.family->placed(chat.request, chat.pos(), chat.text.back());
    }
  }
  uint32_t recordings = 0;

  // `depth` drafts behind each chat's pending id from the model's drafting layer, in its list of `rows` rows: a step a
  // submission, the cards' shares joined on the host.
  std::vector<std::vector<uint32_t>> drafts(std::span<const Chat* const> chats, uint32_t rows, uint32_t depth) {
    ride();
    std::vector<std::vector<uint32_t>> out(chats.size());
    for (uint32_t step = 0; step < depth; ++step) {
      const mqb::speculation::StepList list{.rows = rows, .step = step};
      std::vector<mqb::speculation::StepHead::Row> table;
      for (size_t i = 0; i < chats.size(); ++i)
        table.push_back({chats[i]->request, chats[i]->pos() + step, step == 0 ? chats[i]->text.back() : out[i].back()});
      std::vector<std::unique_ptr<l0::CmdList>> lists;
      for (Card& c : cards_) {
        mqb::speculation::StepHead& head = *c.family->taps().step_head();
        head.set(list, table);
        const std::vector<model::ListWords> words = head.words(list);
        lists.push_back(std::make_unique<l0::CmdList>(l0::CmdList::regular(*c.ctx)));
        for (const model::ListWords& w : words) lists.back()->copy(w.card, w.host, w.bytes);
        head.record(list, *lists.back());
        for (const model::ListWords& w : words) lists.back()->copy(w.host, w.card, w.bytes);
        lists.back()->close();
        c.queue->execute(*lists.back(), c.fence.get());
      }
      for (Card& c : cards_) CHECK(c.fence->wait_for(kSecond));
      for (size_t i = 0; i < chats.size(); ++i) {
        float top = -INFINITY, sum = 0.0f;
        uint32_t id = 0;
        for (Card& c : cards_) {
          mqb::speculation::StepHead& head = *c.family->taps().step_head();
          const mqb::engine::Candidates found = head.found(list);
          CHECK_EQ(found.rows, rows);
          CHECK_EQ(found.values == nullptr, cards() == 1);
          const float value = head.stat(list)[2 * i];
          if (found.values) CHECK(std::bit_cast<float>(found.values[i]) == value);
          if (value > top) top = value, id = found.ids[i];
        }
        for (Card& c : cards_) {
          const float* stat = c.family->taps().step_head()->stat(list) + 2 * i;
          sum += stat[1] * std::exp(stat[0] - top);
        }
        CHECK(sum >= 1.0f && sum <= float(kVocab));   // one over the draft's probability
        out[i].push_back(id);
      }
    }
    return out;
  }
  // Tap row `row` of the last step, which ran in `list`; every card holds the same.
  std::array<uint32_t, 2> tap(const ListKey& list, uint32_t row) {
    std::array<uint32_t, 2> first{};
    for (Card& c : cards_) {
      const mqb::speculation::Taps& taps = c.family->taps();
      CHECK_EQ(taps.rows().row_bytes(), sizeof first);
      std::array<uint32_t, 2> now{};
      const auto* at = static_cast<const uint8_t*>(taps.step_taps(list));
      CHECK(at != nullptr);
      c.copies->copy(now.data(), at + row * sizeof now, sizeof now);
      if (&c == &cards_[0]) first = now;
      CHECK(now == first);
    }
    return first;
  }

  // The cards' answers for a list's rows, best first over the whole vocabulary.
  std::vector<std::vector<uint32_t>> joined(const ListKey& key, uint32_t place) {
    std::vector<std::vector<uint32_t>> out;
    const model::StepRows first = card(0).step_rows(key, place);
    for (uint32_t row = 0; row < first.rows; ++row) {
      std::vector<std::pair<float, uint32_t>> all;
      for (Card& c : cards_) {
        const model::StepRows s = c.family->step_rows(key, place);
        CHECK_EQ(s.rows, first.rows);
        CHECK_EQ(s.width, first.width);
        CHECK_EQ(s.values == nullptr, cards() == 1);
        for (uint32_t i = row * s.width; i < (row + 1) * s.width; ++i)
          all.push_back({s.values ? std::bit_cast<float>(s.values[i]) : -float(i), s.ids[i]});
      }
      std::ranges::sort(all, [](const auto& a, const auto& b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
      });
      out.emplace_back();
      for (uint32_t i = 0; i < first.width; ++i) out.back().push_back(all[i].second);
    }
    return out;
  }

 private:
  struct List {
    ListKey key;
    std::unique_ptr<l0::CmdList> list;
    uint32_t reach = 0;
  };
  struct Card {
    std::unique_ptr<FamilyCard> family;
    l0::Context* ctx = nullptr;
    std::unique_ptr<l0::Queue> queue{};
    std::unique_ptr<l0::Fence> fence{};
    std::unique_ptr<l0::CmdList> copies{};
    std::vector<List> lists{};
  };

  void make(Card& c, const ListKey& key, uint32_t reach) {
    auto at = std::ranges::find(c.lists, key, &List::key);
    if (at == c.lists.end()) at = c.lists.insert(at, List{key, nullptr, 0});
    if (at->list && at->reach >= reach) return;
    const std::vector<model::ListWords> words = c.family->words(key);
    auto list = std::make_unique<l0::CmdList>(l0::CmdList::regular(*c.ctx));
    for (const model::ListWords& w : words) list->copy(w.card, w.host, w.bytes);
    at->reach = c.family->record(key, reach, *list);
    CHECK(at->reach >= reach);
    for (const model::ListWords& w : words) list->copy(w.host, w.card, w.bytes);
    list->close();
    at->list = std::move(list);
    recordings += &c == &cards_[0];
  }
  void ride() {
    for (const ListKey& k : std::exchange(front_, {})) run(k);
  }
  void run(const ListKey& key) {
    if (events_)
      for (uint32_t i = 0; i < events_->size(); ++i) events_->host_reset(i);
    for (uint32_t i = 0; i < cards(); ++i) {   // the last card first: none may count on another's list having run
      Card& c = cards_[cards() - 1 - i];
      c.queue->execute(*std::ranges::find(c.lists, key, &List::key)->list, c.fence.get());
    }
    for (Card& c : cards_) CHECK(c.fence->wait_for(kSecond));
  }
  void move(uint32_t request, uint32_t pos, bool load, std::span<uint8_t> image, bool snapshot = false) {
    for (Card& c : cards_) {
      std::vector<mqb::mnemosyne::CopyPiece> pieces;
      c.family->state_pieces(request, pos, load, snapshot, pieces);
      carry(c, pieces, load, image);
    }
  }
  void rows(const Chat& chat, bool load, std::span<uint8_t> image) {
    for (Card& c : cards_) {
      std::vector<mqb::mnemosyne::CopyPiece> pieces;
      c.family->kv_pieces(0, chat.pos(), chat.pages, load, pieces);
      carry(c, pieces, load, image);
    }
  }
  void carry(Card& c, std::span<const mqb::mnemosyne::CopyPiece> pieces, bool load, std::span<uint8_t> image) {
    for (const mqb::mnemosyne::CopyPiece& p : pieces) {
      CHECK_EQ(size_t(p.card), size_t(&c - cards_.data()));
      CHECK(p.at + (p.count - 1) * p.host_step() + p.row_bytes <= image.size());
      for (size_t i = 0; i < p.count; ++i) {
        uint8_t *dev = p.dev + i * p.dev_step(), *host = image.data() + p.at + i * p.host_step();
        if (load) c.copies->copy(dev, host, p.row_bytes);
        else c.copies->copy(host, dev, p.row_bytes);
      }
    }
  }

  std::unique_ptr<UbersMeerFiber::Mailbox> mail_;
  std::unique_ptr<l0::SyncEventPool> events_;
  std::vector<Card> cards_;
  std::vector<ListKey> front_;   // Keep lists that ride in front of the next submission
};

// The table's first list of a role that takes these rows of these requests at a position.
inline ListKey list_for(Copy& copy, ListRole role, uint32_t rows, uint32_t pos, std::span<const uint32_t> requests,
                 bool bound = false) {
  const std::span<const ListRow> lists = copy.card(0).lists();
  for (uint32_t i = 0; i < lists.size(); ++i) {
    const ListRow& l = lists[i];
    if (l.role != role || l.rows < rows || l.bound != bound) continue;
    if (pos < l.from || (l.upto != 0 && pos + rows > l.upto)) continue;
    const bool own = l.most == 0;
    if (own ? requests.size() != 1 : requests.size() < l.least || requests.size() > l.most) continue;
    ListKey key{.list = i};
    if (own || l.bound)
      for (uint32_t q : requests) key.requests[key.n++] = uint8_t(q);
    return key;
  }
  std::fprintf(stderr, "no list of %u rows for %zu requests at %u\n", rows, requests.size(), pos);
  std::exit(1);
}
inline StepRun run_of(const Chat& c, std::span<const uint32_t> ids, uint32_t row0 = 0,
                      std::span<const uint8_t> parent = {}) {
  return {.request = c.request, .pos = c.pos(), .ids = ids, .parent = parent, .row0 = row0, .pages = c.pages};
}
// One row: the pending id is read, the next one written behind it.
inline void plain(Copy& copy, Chat& c) {
  const ListKey key = list_for(copy, ListRole::Step, 1, c.pos(), std::array{c.request});
  const std::array ids{c.text.back()};
  const std::array runs{run_of(c, ids)};
  const uint32_t next = copy.step(key, runs)[0];
  copy.keep(std::array{Kept{.list = key, .request = c.request, .had = 1, .rows = 1, .pos = c.pos(), .next = next}});
  c.text.push_back(next);
}
inline Chat chat(Copy& copy, uint32_t request, uint32_t first_id, uint32_t first_page) {
  Chat c{.request = request, .text = {first_id}};
  for (uint32_t i = 0; i < 5; ++i) c.pages.push_back((first_page + 8 * i) % kPages);   // not in order in the pool
  copy.pages(c);
  return c;
}

}  // namespace small
