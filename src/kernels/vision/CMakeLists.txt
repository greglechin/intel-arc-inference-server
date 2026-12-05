# The vision tower's kernels (docs/12-kernels.md, "Vision tower kernels"): one binary each, the GEMM epilogue in four
# forms of one source. Fixed shapes (1152 wide, 16 heads of 72), so no shape is in a name. tools/probe/vision_pocl.py
# reads the DEFINES of these lines to build each source on the CPU the way the card's binary is built: keep one
# add_ocloc_kernel to a line.
set(VIS_CL ${CMAKE_CURRENT_SOURCE_DIR})
add_ocloc_kernel(vis_ln SOURCE ${VIS_CL}/vis_ln.cl)
add_ocloc_kernel(vis_embed_pos SOURCE ${VIS_CL}/vis_embed.cl)
add_ocloc_kernel(vis_qkv SOURCE ${VIS_CL}/vis_qkv.cl)
add_ocloc_kernel(vis_attn SOURCE ${VIS_CL}/vis_attn.cl OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(vis_flash_attn SOURCE ${VIS_CL}/vis_flash_attn.cl OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(vis_epi_bias SOURCE ${VIS_CL}/vis_epi.cl DEFINES EPI=0)
add_ocloc_kernel(vis_epi_resid SOURCE ${VIS_CL}/vis_epi.cl DEFINES EPI=1)
add_ocloc_kernel(vis_epi_gelu_tanh SOURCE ${VIS_CL}/vis_epi.cl DEFINES EPI=2)
add_ocloc_kernel(vis_epi_gelu_erf SOURCE ${VIS_CL}/vis_epi.cl DEFINES EPI=3)
set(B70_VISION_KERNELS kernel_vis_ln kernel_vis_embed_pos kernel_vis_qkv kernel_vis_attn kernel_vis_flash_attn
    kernel_vis_epi_bias kernel_vis_epi_resid kernel_vis_epi_gelu_tanh kernel_vis_epi_gelu_erf
    CACHE INTERNAL "the vision tower's device binaries")
