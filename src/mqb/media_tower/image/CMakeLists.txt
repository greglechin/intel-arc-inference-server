# Pictures on the host: decoding, the resizes, the cut into patches, a processor's configuration. No device code.
add_library(b70_mqb_media_image STATIC decode.cc resize.cc patches.cc processor_file.cc)
target_include_directories(b70_mqb_media_image PUBLIC ${CMAKE_SOURCE_DIR}/src)
# libwebp decodes WebP input (PIL decodes it with the same library, so the pixels are the ones load_image gets). It is
# opened at run time (libwebp.so.7, dlopen): the build needs neither its headers nor the library, and a server without
# it refuses WebP images alone.
target_link_libraries(b70_mqb_media_image PRIVATE b70_third_party_stb ${CMAKE_DL_LIBS})
# What every image tower shares: the launches of a tower's layers (walk.cc), a tower on its card (tower.cc) and a model's
# side of pictures on the host (units.cc).
add_library(b70_mqb_media_image_tower STATIC walk.cc tower.cc units.cc)
target_include_directories(b70_mqb_media_image_tower PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_mqb_media_image_tower PUBLIC b70_mqb_media_image b70_mqb_media_tower_parts b70_prefill_host b70_l0)
b70_target_kernel_dir(b70_mqb_media_image_tower)
