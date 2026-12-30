# The draft tree's kept path (b70_row_moves), and the library a model's captured lists and their buffers join from the
# model's own folder (b70_runtime).
# The moves of a draft tree's kept path, for every model's engine.
add_library(b70_row_moves STATIC row_moves.cc path_mover.cc)
target_include_directories(b70_row_moves PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_row_moves PUBLIC b70_l0)
b70_target_kernel_dir(b70_row_moves)

# The lists of kernels that take a row by its words: the table and the words, host arithmetic.
add_library(b70_row_lists STATIC row_lists.cc)
target_link_libraries(b70_row_lists PUBLIC b70_model)

add_library(b70_runtime STATIC)
target_include_directories(b70_runtime PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_runtime PUBLIC b70_l0 b70_row_moves b70_model b70_mqb_loader b70_plan)
b70_target_kernel_dir(b70_runtime)
