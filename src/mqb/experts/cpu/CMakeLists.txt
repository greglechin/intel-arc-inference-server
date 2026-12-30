# The CPU's arithmetic for experts in host memory: the pool of threads they run on. The loops of the form
# a model names are compiled in its own folder (expert_q4_run.h, expert_latent_run.h). Built with the repo's -march=broadwell; the AVX-512
# loops carry their own `target` attribute and are chosen at runtime.
add_library(b70_mqb_experts_cpu pool.cc expert_q4.cc)
target_include_directories(b70_mqb_experts_cpu PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_mqb_experts_cpu PUBLIC b70_common pthread)
