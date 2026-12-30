#include "mqb/speculation/kinds/dflash/forms.h"

namespace mqb::speculation::dflash {

std::span<const Form* const> forms() {
  static const Form* const all[] = {
      &tiled_form(),
      &packed4_form(),
  };
  return all;
}

}  // namespace mqb::speculation::dflash
