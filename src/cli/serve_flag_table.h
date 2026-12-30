#pragma once
// b70-serve's flags that only some models take, one table: a flag names the property a model must have for it (it
// writes, it answers the chat routes, it takes pictures) or is taken by the models that name it. A flag of a property
// the model lacks is refused before any card opens, with what the model does instead; one only some models name
// changes nothing on the others and is one line there.
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "cli/serve_flags.h"

namespace cli::serve {

enum class FlagScope {
  Writes,     // a model that writes; another reads a request once and is done
  Chat,       // a model with chat routes
  Pictures,   // a model that takes pictures
  Named,      // only the models that name it (ModelFlags::takes)
};

struct FlagRow {
  const char* name;                                          // "--layers"
  std::optional<std::string> (*given)(const Flags&);         // the value as given ("" for a switch); none: not given
  FlagScope scope;
  // Writes, Chat, Pictures: what a model outside does instead ("it answers from one read and drafts nothing").
  // Named: why nothing changes, said of the model ("it keeps every weight on the cards").
  const char* why;
};

// The table, in the order its refusals are said.
std::span<const FlagRow> flag_table();

// What one model says about the table.
struct ModelFlags {
  std::string_view model;                    // as the lines name it
  bool writes = true, chat = true, pictures = true;
  std::vector<const char*> takes = {};       // the FlagScope::Named flags it takes
};

// Throws std::runtime_error for the first flag given that `m` cannot keep: "--x: <model> writes no text: <what it does
// instead>; drop the flag". Returns one line for each flag given that changes nothing on it: "--x has no effect on <model>
// (<why>)".
std::vector<std::string> check_flags(const Flags& f, const ModelFlags& m);

}  // namespace cli::serve
