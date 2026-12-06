#pragma once
// b70-serve's new-version check: once the server is up, a detached thread asks GitHub for the latest release and
// prints one line when it is newer than this build. Every failure (offline, no CA store, a timeout, the rate limit,
// an unexpected answer, a development version) prints nothing. Tested by tests/server/update_check_test.cc.
#include <string>
#include <string_view>

namespace server {

// The line to print when release tag `tag` ("vX.Y.Z") is newer than `version` ("X.Y.Z"), else empty (also when
// either is not of that form).
std::string update_line(std::string_view version, std::string_view tag);

// Starts the check on a detached thread and returns at once.
void start_update_check();

}  // namespace server
