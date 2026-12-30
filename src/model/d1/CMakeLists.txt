# d1-Omni-2B and d1-2B (LFM3's text model) as a plug-in (model/model_family.h): a model that does not write. Its card over
# the prompt pass's kernels, the audio encoder as a tower of media input, and the host side of its routes (prompts,
# packing, readouts, written values).
add_library(b70_family_d1 STATIC card.cc int8_export.cc audio.cc decide.cc written.cc routes.cc family.cc)
target_include_directories(b70_family_d1 PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_family_d1 PUBLIC b70_model b70_mqb_loader b70_lfm3_model b70_prefill_host b70_l0 b70_mqb_media_tower b70_tokenizer
                      b70_third_party_json b70_mqb_media_audio_tower)
b70_target_kernel_dir(b70_family_d1)
