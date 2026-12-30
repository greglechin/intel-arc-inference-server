# SpeculationEngine: the drafters of one copy of a model, for every model, every kind of drafter and any number of
# cards. It knows no model and no kind: a model plugs in its taps, a kind its drafter, the conductor runs its lists.
add_library(b70_mqb_speculation STATIC speculation_engine.cc tapped_rows.cc)
target_include_directories(b70_mqb_speculation PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_mqb_speculation PUBLIC b70_l0 b70_model b70_mqb_prefill b70_row_moves)

# The block drafter's flow (DFlash 2, DSpine) over a recorder of its layers: no checkpoint, no kernels of its own.
add_library(b70_mqb_speculation_dflash STATIC kinds/dflash/drafter.cc)
target_include_directories(b70_mqb_speculation_dflash PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_mqb_speculation_dflash PUBLIC b70_mqb_speculation b70_dflash_plan)

# The kinds of drafter the build holds, each a folder of kinds/, entered in kinds/kinds.cc.
add_library(b70_mqb_speculation_kinds STATIC kinds/kinds.cc kinds/dflash/kind.cc kinds/dflash/forms.cc
                                         kinds/dflash/block.cc kinds/dflash/ranking.cc
                                         kinds/dflash/card_sum.cc kinds/dflash/wide.cc kinds/dflash/tiled.cc kinds/dflash/tensors.cc
                                         kinds/dflash/packed4.cc kinds/dspark/kind.cc kinds/mtp/kind.cc)
target_include_directories(b70_mqb_speculation_kinds PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_mqb_speculation_kinds PUBLIC b70_mqb_speculation_dflash b70_dflash_model b70_mqb_loader b70_prefill_host)
b70_target_kernel_dir(b70_mqb_speculation_kinds)

# The block drafters' sizes and rows.
add_subdirectory(dflash)
