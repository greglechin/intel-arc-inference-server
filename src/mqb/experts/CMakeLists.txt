# The routed experts that do not all lie on the cards. Which ones do (tier.cc) is host arithmetic of its own, for the
# plan made before anything is loaded; the rest needs the driver: the read ahead, the loans, the experts the CPU computes
# (cpu/ holds its arithmetic).
add_subdirectory(cpu)
add_library(b70_mqb_experts_plan STATIC tier.cc pool_loans.cc host_room.cc)
target_include_directories(b70_mqb_experts_plan PUBLIC ${CMAKE_SOURCE_DIR}/src)
add_library(b70_mqb_experts STATIC ahead.cc lend.cc host.cc experts.cc profile.cc)
target_include_directories(b70_mqb_experts PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_mqb_experts PUBLIC b70_l0 b70_mqb_experts_plan b70_mqb_experts_cpu b70_mqb_loader)
# A layer of them in a step, a list of rows and a prompt chunk (src/mqb/blocks/expert_layer.h).
add_library(b70_mqb_expert_layer STATIC ../blocks/expert_layer.cc)
target_include_directories(b70_mqb_expert_layer PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_mqb_expert_layer PUBLIC b70_mqb_experts)
