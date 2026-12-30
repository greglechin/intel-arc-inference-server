// Not built: model_settings_refusal_test runs the compiler over this file and holds its message. A settings file
// model::Settings does not take stops the build with the file, the line, the field and the reason.
#include "common/jsonc_reflect.h"
#include "embeds/test_data.h"
#include "model/settings.h"

constexpr char kText[] = {
#embed "settings_bad.jsonc"
};
constexpr auto kRead = common::jsonc::read<model::Settings>("tests/model/settings_bad.jsonc", {kText, sizeof kText});
static_assert(kRead.ok, kRead.error);

int main() { return 0; }
