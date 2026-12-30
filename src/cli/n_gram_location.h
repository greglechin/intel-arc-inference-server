#pragma once
// --n-gram-location: where the n-gram table's rows are kept (the flag's values). A header of its
// own, so that a flags struct names the values without the engine's headers.
#include "common/enum_reflect.h"

namespace cli {

// The names are --n-gram-location's spellings, what each does as its refusal lists it.
enum class NGramLocation {
  Ssd [[=common::Name("ssd", "the n-gram table's rows read from the drive as each step needs them")]],
  Ram [[=common::Name("ram", "pinned in host memory")]],
  Auto [[=common::Name("auto", "ram on more than one card where host memory holds the table and leaves the prefix cache its room, else ssd")]],
};

}  // namespace cli
