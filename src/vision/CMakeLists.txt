# Host-side image decoding and preprocessing for the vision tower: no device code.
add_library(b70_vision STATIC image.cc inkling_image.cc)
target_include_directories(b70_vision PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_vision PRIVATE b70_third_party_stb)
