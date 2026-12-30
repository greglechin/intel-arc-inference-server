# Muse Glimmer 1.5 as a plug-in (model/model_family.h). The lists table and a step's words are host arithmetic in an
# archive of their own.
add_library(b70_family_muse15_host STATIC lists.cc)
target_include_directories(b70_family_muse15_host PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_family_muse15_host PUBLIC b70_model)

# Its side of pictures: the image processor (picture.cc), the vision tower (tower.cc) and the two as one (media.cc).
add_library(b70_muse15_media STATIC picture.cc tower.cc media.cc)
target_link_libraries(b70_muse15_media PUBLIC b70_mqb_media_image_tower)
b70_target_kernel_dir(b70_muse15_media)

add_library(b70_family_muse15 STATIC card.cc record.cc prompt.cc family.cc)
target_include_directories(b70_family_muse15 PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_family_muse15 PUBLIC b70_family_muse15_host b70_l0 b70_row_moves b70_mqb_loader b70_mqb_speculation b70_muse_model
                      b70_dflash_model b70_muse15_media b70_mqb_prefill)
b70_target_kernel_dir(b70_family_muse15)
# Its chat format (chat.h): the prompt's renderer and the parser of an answer. Host only.
add_library(b70_muse15_chat STATIC chat.cc chat_muse.cc chat_output.cc)
target_link_libraries(b70_muse15_chat PUBLIC b70_mqb_chat)
