# Vendored single headers (third_party/VERSIONS is the pin record). SYSTEM so
# -Werror applies to our code, not theirs.
add_library(b70_third_party_json INTERFACE)
target_include_directories(b70_third_party_json SYSTEM INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/json)

add_library(b70_third_party_minja INTERFACE)
target_include_directories(b70_third_party_minja SYSTEM INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/minja)
target_link_libraries(b70_third_party_minja INTERFACE b70_third_party_json)
# SYSTEM does not cover middle-end warnings on code inlined into our functions: g++ 15 at
# -O2 reports a false -Warray-bounds inside nlohmann::ordered_map's tuple compare, inlined
# from minja's builtins (chat_template.cc, minja_ext_test.cc; clang does not warn).
target_compile_options(b70_third_party_minja INTERFACE $<$<CXX_COMPILER_ID:GNU>:-Wno-array-bounds>)

# cpp-httplib, built once: httplib/split.py cuts the vendored single header at its own marks into the declarations
# (httplib.h) and the implementation (httplib.cc), in the build tree. Every file that includes <httplib.h> reads the
# declarations only; the server library, b70-serve's d1 route and the server tests no longer compile the implementation
# each.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(_httplib_split ${CMAKE_CURRENT_BINARY_DIR}/httplib_split)
add_custom_command(
  OUTPUT ${_httplib_split}/httplib.h ${_httplib_split}/httplib.cc
  COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_CURRENT_SOURCE_DIR}/httplib/split.py
          ${CMAKE_CURRENT_SOURCE_DIR}/httplib/httplib.h ${_httplib_split}
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/httplib/httplib.h ${CMAKE_CURRENT_SOURCE_DIR}/httplib/split.py
  COMMENT "httplib: declarations and implementation apart"
  VERBATIM)
add_library(b70_third_party_httplib STATIC ${_httplib_split}/httplib.cc ${_httplib_split}/httplib.h)
target_include_directories(b70_third_party_httplib SYSTEM PUBLIC ${_httplib_split})
target_link_libraries(b70_third_party_httplib PUBLIC pthread)
# HTTPS for b70-serve's new-version check (server/update_check.cc). On the httplib target, not that one file: the
# define changes httplib's own classes (httplib::Request gains a member), so every file that includes httplib.h and
# links into one binary must agree on it.
find_package(OpenSSL 3 REQUIRED)
target_compile_definitions(b70_third_party_httplib PUBLIC CPPHTTPLIB_OPENSSL_SUPPORT)
target_link_libraries(b70_third_party_httplib PUBLIC OpenSSL::SSL OpenSSL::Crypto)
# The same false -Warray-bounds with HTTPS on: g++ 16.2 at -O2 follows httplib::Client's https branch (a ClientImpl
# allocation read as an SSLClient) into a file that only builds an http client (reconfigure_server_test.cc).
target_compile_options(b70_third_party_httplib PUBLIC $<$<CXX_COMPILER_ID:GNU>:-Wno-array-bounds>)
# the library's own code is not held to this tree's warnings
target_compile_options(b70_third_party_httplib PRIVATE -w)

add_library(b70_third_party_stb INTERFACE)
target_include_directories(b70_third_party_stb SYSTEM INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})

add_library(b70_third_party_dr_libs INTERFACE)
target_include_directories(b70_third_party_dr_libs SYSTEM INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
