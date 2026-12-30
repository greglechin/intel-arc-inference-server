# A copy of a model of the registry as the server's scheduler has it.
add_library(b70_mqb_serve STATIC mqb_served.cc)
target_include_directories(b70_mqb_serve PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_mqb_serve PUBLIC b70_mqb_engine_sides b70_mqb_berghain b70_mqb_scheduler)
# Memory as arithmetic, before anything is allocated, with no Level Zero dependency: the pool's forms and pages, the
# planner that adds a card's parts up (memory_plan.cc), and what a model's plug-in adds of its own.
add_library(b70_plan STATIC ${CMAKE_SOURCE_DIR}/src/mqb/mnemosyne/kv_form.cc memory_plan.cc
            vram_bars.cc) # the startup log's VRAM chart per card
target_include_directories(b70_plan PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_plan PUBLIC b70_model)
