# The binaries of support/: probes of the device and the empty launch.
# Included by src/kernels/CMakeLists.txt, whose builders and shared settings it uses.

add_ocloc_kernel(support_noop SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/support/noop.cl)
# launched once a context, before any other kernel (l0::Context::reserve_scratch)
add_ocloc_kernel(support_scratch_reserve SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/support/scratch_reserve.cl)
add_ocloc_kernel(support_bw_sum SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/support/bw_sum.cl)
add_ocloc_kernel(support_bw_sum_sweep SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/support/bw_sum.cl DEFINES BW_SWEEP=1)
add_ocloc_kernel(support_bw_sum_lsc SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/support/bw_sum.cl DEFINES BW_LSC=1)
add_ocloc_kernel(support_ctrl_read SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/support/ctrl_read.cl)
add_ocloc_kernel(support_host_read SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/support/host_read.cl)

# --- The execution-context probe ---------------------------
# Bound only by tests/mqb/prefill/context_test.cc; it proves the immediate list's
# in-order execution and per-launch argument binding empirically.
add_ocloc_kernel(support_chain_probe SOURCE ${B70_KERNEL_SRC_DIR}/support/chain_probe.cl)
