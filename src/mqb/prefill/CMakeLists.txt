# XMXCaesar: how a prompt is read, for every model and number of cards. It knows no model and no card engine: the
# cut is host arithmetic, the walk runs over the fiber's exchange and a model's prompt units.
add_library(b70_mqb_prefill STATIC cut.cc ids.cc order.cc xmx_caesar.cc)
target_include_directories(b70_mqb_prefill PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_mqb_prefill PUBLIC b70_l0 b70_model)
# The prefill path's host half: context.cc is the Level Zero list, and every
# prefill GEMM runs on it.
set(B70_PREFILL_HOST_SRC context.cc kernels.cc gdn.cc
    profile.cc gemm_l0.cc int8.cc)
add_library(b70_prefill_host STATIC ${B70_PREFILL_HOST_SRC})
target_include_directories(b70_prefill_host PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_prefill_host PUBLIC b70_l0 b70_model b70_mqb_loader b70_runtime PkgConfig::ZE)
b70_target_kernel_dir(b70_prefill_host)
