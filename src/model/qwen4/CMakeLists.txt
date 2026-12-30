# --- Qwen4-35B-A3B and Qwen3.8-Flash-Next as plug-ins --------------------------------
# One family (model_family.h): its lists as data and its memory plan, a card's share, the prompt units and the taps, with
# Flash-Next's own part (a prompt's n-gram rows from the drive).
#
# b70_qwen4exp_plan: the weights' and the state's sizes and the planner as device-free arithmetic (sizes.cc) and the experts'
# forms (expert_forms.cc) - host only, so tests/model/qwen4/qwen4exp_plan_test.cc runs without a card. It takes the max_len grid from b70_plan, the loader's byte
# formulas (header-only model/qwen4/layout.h).
add_library(b70_qwen4exp_plan STATIC chunk_units.cc sizes.cc expert_forms.cc)
target_include_directories(b70_qwen4exp_plan PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_qwen4exp_plan PUBLIC b70_qwen4exp_model b70_plan b70_mqb_experts_plan b70_flash_next_cpu_expert
                      b70_kernel_dir)
# b70_qwen4_weights: a checkpoint's forms (checkpoint.cc), its weights as a table (tensors.cc) and their load (load.cc),
# and Flash-Next's n-gram table: its files and hash, its rows pinned in host memory (pin.cc) or read from the drive.
add_library(b70_qwen4_weights STATIC checkpoint.cc tensors.cc load.cc ../flash_next/ngram/table.cc ../flash_next/ngram/pin.cc
            ../flash_next/ngram/reader.cc)
target_include_directories(b70_qwen4_weights PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_qwen4_weights PUBLIC b70_mqb_loader b70_qwen4exp_model b70_qwen4exp_plan b70_l0)
# the row check's record names the engine version (ngram/table.cc)
target_compile_definitions(b70_qwen4_weights PRIVATE B70_VERSION="${PROJECT_VERSION}")
# b70_qwen4_share: what a card computes with - the buffers, the prompt chunk's walk
# (over mqb::prefill's Context and gemm_l0), the n-gram rows from the drive.
add_library(b70_qwen4_share STATIC buffers.cc prompt.cc ../flash_next/ple_stage.cc)
target_include_directories(b70_qwen4_share PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_qwen4_share PUBLIC b70_l0 b70_qwen4_weights b70_qwen4exp_plan b70_runtime b70_prefill_host
                      b70_mqb_expert_layer b70_flash_next_cpu_expert)
b70_target_kernel_dir(b70_qwen4_share)
# Flash-Next's experts on the CPU, bit for bit the card's: no product and sum contracted into an fma.
add_library(b70_flash_next_cpu_expert STATIC ../flash_next/cpu_expert.cc)
set_source_files_properties(../flash_next/cpu_expert.cc PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
target_include_directories(b70_flash_next_cpu_expert PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_flash_next_cpu_expert PUBLIC b70_mqb_experts_cpu)
add_library(b70_qwen4_lists STATIC lists.cc)
target_include_directories(b70_qwen4_lists PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_qwen4_lists PUBLIC b70_model b70_qwen4exp_plan)
add_library(b70_qwen4_family STATIC family.cc plan.cc copy.cc card.cc record.cc state.cc load_check.cc
            units.cc taps.cc ../flash_next/prompt_rows.cc)
target_include_directories(b70_qwen4_family PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_qwen4_family PUBLIC b70_qwen4_lists b70_qwen4_share b70_mqb_prefill b70_mqb_speculation b70_qwen_vision)
b70_target_kernel_dir(b70_qwen4_family)
b70_target_kernel_dir(b70_qwen4_lists)
# b70_qwen4_chat: Qwen4-35B-A3B's chat format (chat.h), the release's own encoder over the XML dialect. Host only.
add_library(b70_qwen4_chat STATIC chat.cc chat_qwen4.cc)
target_link_libraries(b70_qwen4_chat PUBLIC b70_mqb_chat)
