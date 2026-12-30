# b70_dflash_plan: the buffers' sizes, the planner's term (mqb::serve::DrafterPlan) and the RoPE table as device-free
# arithmetic (dflash_sizes.cc), the batched draft's packing and row tables (dflash_rows.cc) - host only, so
# tests/mqb/speculation/dflash_plan_test.cc and dflash_rows_test.cc run without a card.
add_library(b70_dflash_plan STATIC dflash_sizes.cc dflash_rows.cc)
target_include_directories(b70_dflash_plan PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_dflash_plan PUBLIC b70_dflash_model b70_plan)
