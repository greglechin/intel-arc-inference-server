# The side of pictures the Qwen family's plug-ins share: the image processor (picture.cc), the vision tower (tower.cc)
# and the two as one (media.cc).
add_library(b70_qwen_vision STATIC picture.cc tower.cc media.cc)
target_link_libraries(b70_qwen_vision PUBLIC b70_mqb_media_image_tower)
b70_target_kernel_dir(b70_qwen_vision)
