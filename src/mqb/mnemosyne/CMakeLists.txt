# The KV memory: the page pool and its rules (header only), and the prefix cache with its tiers in host memory and
# on disk.
add_library(b70_mqb_mnemosyne STATIC mqb_mnemosyne.cc prefix_cache.cc prefix_disk.cc)
target_include_directories(b70_mqb_mnemosyne PUBLIC ${CMAKE_SOURCE_DIR}/src)
