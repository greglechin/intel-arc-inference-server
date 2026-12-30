# MQBEngine: one copy of a model on its cards.
#
# The card engine: a model's share on card r of N as the conductor drives it, written once for every model against
# the interface a model plugs into (model/model_family.h).
add_library(b70_mqb_engine_card STATIC card/lists.cc card/step.cc card/keep.cc card/chat.cc conductor.cc copy_seats.cc)
target_include_directories(b70_mqb_engine_card PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_mqb_engine_card PUBLIC b70_l0 b70_model b70_mqb_mnemosyne b70_mqb_speculation)

# The conductor as the other components see it: the drafters' cards, the prompt pass's copy, the rounds' cards;
# and the maker of a whole copy from a model's plug-in (copy.h).
add_library(b70_mqb_engine_sides STATIC sides/draft_cards.cc sides/prompt_copy.cc sides/batch_cards.cc sides/batch_drafters.cc
            sides/batch_prompts.cc sides/prices.cc copy.cc)
target_include_directories(b70_mqb_engine_sides PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_mqb_engine_sides PUBLIC b70_mqb_engine_card b70_mqb_speculation b70_mqb_prefill)
b70_target_kernel_dir(b70_mqb_engine_sides)   # a copy's start holds the kernel directory against its list
