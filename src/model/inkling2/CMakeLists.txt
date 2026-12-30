# Its side of pictures: the image processor (picture.cc), the vision tower (tower.cc) and the two as one (media.cc).
add_library(b70_inkling2_media STATIC picture.cc tower.cc media.cc)
target_link_libraries(b70_inkling2_media PUBLIC b70_mqb_media_image_tower)
b70_target_kernel_dir(b70_inkling2_media)

# Inkling 2 Mini as a plug-in: what it is (family.cc), a card's share of it (share.cc) and the card engine's questions
# (card.cc), its decode lists' launches (decode.cc), its prompt units (prompt.cc), a chat's bytes (state.cc), what a
# drafter reads (taps.cc) and the launches of its own drafter (dspark.cc). Its weights are a table (tensors.cc).
add_library(b70_inkling2_family STATIC family.cc card.cc lists.cc share.cc decode.cc expert_forms.cc prompt.cc state.cc
                                       taps.cc dspark.cc tensors.cc)
target_include_directories(b70_inkling2_family PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_inkling2_family PUBLIC b70_l0 b70_row_moves b70_model b70_inkling2_model b70_mqb_loader
                      b70_inkling2_media b70_mqb_expert_layer b70_mqb_speculation PRIVATE b70_plan b70_dflash_plan)
b70_target_kernel_dir(b70_inkling2_family)
# Its chat format (chat.h): what the template is asked and the parser of an answer. Host only.
add_library(b70_inkling2_chat STATIC chat.cc chat_output.cc)
target_link_libraries(b70_inkling2_chat PUBLIC b70_mqb_chat)
