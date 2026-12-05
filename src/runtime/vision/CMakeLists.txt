# The vision tower of Qwen4-35B-A3B on one card (VisionTower): model.visual.* onto the device and the 27-block ViT +
# patch merger as pf_gemm launches and the src/kernels/vision kernels. Its own archive: a target that does not
# encode images links none of it.
add_library(b70_vision_tower STATIC vision_tower.cc)
target_include_directories(b70_vision_tower PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_vision_tower PUBLIC b70_prefill_host b70_loader b70_l0)
b70_target_kernel_dir(b70_vision_tower)
