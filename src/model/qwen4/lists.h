#pragma once
// The lists of Qwen4-35B-A3B and Qwen3.8-Flash-Next as data: the table the card engine takes (model::ListRow), and for
// each of its rows what the recorder and the words of a step need to know. Host arithmetic, no device.
//
// Every request has buffers of its own (its state, its rows' scratch, its Control), and a list's launches are bound to
// them. A list of several requests runs what is one product for all rows (the embedding, the linears, the experts, the
// head) on the buffers of a row stage, 16, 32 or 64 rows wide, and each request's own part on that request's buffers.
//
// The wide forms (5 to 8 rows of one request, 16, and a request's 8 rows among several) write no slot of the rings a
// layer keeps of its last positions, since a row that is not kept must leave nothing the next step reads: a Keep list
// writes the kept rows' slots.
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "model/model_family.h"
#include "model/qwen4/qwen4exp.h"
#include "model/qwen4/sizes.h"

namespace model::qwen4 {

enum class Form : uint8_t {
  First,      // the first position with the MTP head: there is no row before it, so the head writes no K/V
  Rows,       // 1..4 rows of one request
  Wide,       // 5..8 or 16 rows of one request
  Shared,     // several requests on a row stage, each its places of the deal
  Settle,     // the recurrent layers' kept rows into their states
  HeadRow,    // the hidden row behind the last kept row to where the head reads it (ListRow::kept rows)
  Rings,      // the kept rows' ring slots after a wide form
  Path,       // the rows of a tree's kept path to the places a chain has them
  Best,       // each row's best ids of the step before it
};

// What a list is, beside its row of the table.
struct ListForm {
  Form form = Form::Rows;
  uint32_t rows = 1;        // the rows its launches run at
  uint32_t stage = 0;       // Shared: the row stage's rows
  bool tree = false;        // Wide, Shared: its requests' rows are draft trees
};

// What a copy has, as the table needs it.
struct ListsAsk {
  uint32_t cards = 1, requests = 1;
  bool head = false;          // the MTP head drafts
  uint32_t draft_most = 0;    // the drafts a step verifies at most
  bool trees = false;         // a block drafter's drafts may branch
  bool host_experts = false;  // a part of the experts can be computed on the host: a second variant of a list
  bool deterministic = false;
  // Whether the best ids of the first `rows` rows of a list can be read on every card (null: no).
  std::function<bool(uint32_t rows)> best{};
  // Which binaries are built, by name (kernels::path's files).
  std::function<bool(const std::string&)> built{};
};

struct Lists {
  std::vector<ListRow> rows;
  std::vector<ListForm> forms;            // [rows.size()]
  std::vector<uint32_t> stages;           // the row stages the table uses, ascending
  uint32_t deepest = 1;                   // the most rows a request's run has: its pending id and its drafts
  const ListForm& form(const ListKey& key) const { return forms.at(key.list); }
  const ListRow& row(const ListKey& key) const { return rows.at(key.list); }
  // The rows of place `place` of a Shared list, and its first row in it.
  uint32_t places(const ListKey& key) const { return uint32_t(row(key).deal.size()); }
  uint32_t width(const ListKey& key, uint32_t place) const { return row(key).deal[place]; }
  uint32_t first(const ListKey& key, uint32_t place) const;
  // Whether that place's rows are a wide form (a Keep list writes their ring slots).
  bool rings(const ListKey& key, uint32_t place) const;
  // The Keep lists of a request: the ring slots (UINT32_MAX: no wide form), the head's row after `kept` rows.
  uint32_t rings_list = UINT32_MAX, settle_list = UINT32_MAX, head_row_list = UINT32_MAX;
  uint32_t path_list = UINT32_MAX;        // UINT32_MAX: no list takes trees
  uint32_t tree_rows() const;             // the rows of the widest list of trees (0: none)
  uint32_t head_row(uint32_t kept) const { return head_row_list + kept - 1; }
};

Lists lists_of(const Qwen4ExpDesc& d, const ListsAsk& ask);

// The names a list of trees runs under: the chain build's with this behind it.
inline constexpr const char* kTree = "_TREE";

// The rows of a draft step over `requests` requests: 1 to 4, 8 or 16, a row each.
constexpr uint32_t draft_rows(uint32_t requests) { return requests <= kVerifyRows ? requests : requests <= 8 ? 8 : 16; }

// The row stage a list of several requests of `rows` rows runs on.
constexpr uint32_t stage_rows(uint32_t rows) { return rows <= 16 ? 16 : rows <= 32 ? 32 : 64; }

// The kept recordings of a bound list: the sets of requests stepped lately.
inline constexpr uint32_t kKeptSets = 32;

}  // namespace model::qwen4
