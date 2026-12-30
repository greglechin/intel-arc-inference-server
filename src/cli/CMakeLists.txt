# The product binary: `b70-decode`. One request on a copy of a model of the registry, plus argument parsing.
#
# Unlike the tests, which name the handful of variants they bind so a missing
# .bin fails fast and legibly, the CLI depends on every compiled kernel
# (the pattern tools/probe/CMakeLists.txt uses for probe_gemv): it is the whole
# product and must be rebuilt whenever any kernel changes.
add_executable(b70-decode b70_decode.cc)
target_include_directories(b70-decode PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70-decode PRIVATE b70_mqb_serve b70_mqb_speculation_kinds b70_model_registry b70_mqb_loader b70_l0)
b70_target_kernel_dir(b70-decode)
get_property(ALL_KERNELS DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels PROPERTY BUILDSYSTEM_TARGETS)
list(FILTER ALL_KERNELS EXCLUDE REGEX "^kernel_media_")   # the towers' are B70_VISION_KERNELS
add_dependencies(b70-decode ${ALL_KERNELS})
# the same binaries' names, one a line: scratch_size_test's list
list(TRANSFORM ALL_KERNELS REPLACE "^kernel_" "" OUTPUT_VARIABLE _engine_kernels)
list(JOIN _engine_kernels "\n" _engine_kernels)
file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/engine_kernels.txt" CONTENT "${_engine_kernels}\n")

# b70-visiond: the vision sidecar daemon (docs/20-vision-sidecar.md). No tokenizer: it is the socket,
# the handshake and - with --model - the tower and preprocess the text process deliberately does not run.
add_executable(b70-visiond b70_visiond.cc)
target_include_directories(b70-visiond PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70-visiond PRIVATE b70_mqb_media_tower b70_mqb_loader b70_model_registry)
add_dependencies(b70-visiond ${B70_VISION_KERNELS})
b70_target_kernel_dir(b70-visiond)

if(B70_TOKENIZER_ENABLED)
  # The start of a model of the registry (mqb/serve/mqb_serve.h).
  add_executable(b70-serve b70_serve.cc serve_flag_table.cc ${CMAKE_SOURCE_DIR}/src/mqb/serve/mqb_serve.cc serve_lines.cc serve_memory.cc)
  target_include_directories(b70-serve PRIVATE ${CMAKE_SOURCE_DIR}/src)
  target_link_libraries(b70-serve PRIVATE b70_mqb_serve b70_mqb_speculation_kinds b70_model_registry b70_mqb_loader b70_l0
                                          b70_tokenizer b70_server)
  b70_target_kernel_dir(b70-serve)
  add_dependencies(b70-serve ${ALL_KERNELS})
  # b70-lookup: the session store of one model (status, add-tree, drop-tree, rebuild, forget).
  add_executable(b70-lookup b70_lookup.cc)
  target_include_directories(b70-lookup PRIVATE ${CMAKE_SOURCE_DIR}/src)
  target_link_libraries(b70-lookup PRIVATE b70_mqb_loader b70_tokenizer b70_server)
endif()

# the towers of media input (mqb/media_tower/start.h) and their kernels; --vision-sidecar runs them in b70-visiond's process
if(TARGET b70-serve)
  target_link_libraries(b70-serve PRIVATE b70_mqb_media_tower)
  add_dependencies(b70-serve ${B70_VISION_KERNELS})
endif()

# Static reflection (P2996 + P3394 annotations, cli/flags.h): each binary's flags are one struct.
target_compile_options(b70-decode PRIVATE -freflection)
if(TARGET b70-serve)
  target_compile_options(b70-serve PRIVATE -freflection)
endif()
