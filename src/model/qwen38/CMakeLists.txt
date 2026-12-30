# Qwen3.8-27B as a plug-in (model/model_family.h): what it is and its plan (family.cc), a card's share (share.cc), its
# lists as data (lists.cc), their launches (record.cc) and its answers to the card engine (card.cc), its prompt units
# (prompt.cc), what a drafter reads of it (taps.cc), the moves of a kept path (kept_paths.cc).
add_library(b70_family_qwen38 STATIC family.cc share.cc lists.cc card.cc record.cc prompt.cc taps.cc kept_paths.cc)
target_include_directories(b70_family_qwen38 PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_family_qwen38 PUBLIC b70_l0 b70_model b70_mqb_loader b70_plan b70_runtime b70_prefill_host b70_mqb_speculation b70_qwen_vision)
b70_target_kernel_dir(b70_family_qwen38)
# Its own sources of the shared libraries that call or hold them.
target_sources(b70_plan PRIVATE buffer_sizes.cc tp_plan.cc)
target_sources(b70_prefill_host PRIVATE attn.cc gdn.cc linear_l0.cc step.cc)
target_sources(b70_runtime PRIVATE buffers.cc tp_names.cc)
