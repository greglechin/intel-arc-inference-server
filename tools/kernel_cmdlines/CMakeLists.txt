# Lists every device binary src/kernels declares - name | source, from src/kernels | -D defines | options -
# without ocloc, Level Zero or a GPU: add_ocloc_kernel is stubbed to append one line to
# <build>/kernels.txt. Two trees' lists, sorted and diffed, show whether a change moved
# any existing binary's command line (pre-check without a GPU; the GPU machine compares
# the binaries' checksums).
#
#   cmake -S tools/kernel_cmdlines -B /tmp/kc -DTREE=$PWD && sort /tmp/kc/kernels.txt
cmake_minimum_required(VERSION 3.22)
project(kernel_cmdlines NONE)
if(NOT TREE)
  message(FATAL_ERROR "pass -DTREE=<repo root>")
endif()
set(B70_KERNEL_DIR /kernels)
get_filename_component(_kc_tree "${TREE}" ABSOLUTE)
set(B70_KERNEL_SRC_DIR "${_kc_tree}/src/kernels")
function(add_ocloc_kernel NAME)
  cmake_parse_arguments(K "" "SOURCE" "DEFINES;DEPENDS;OPTIONS;INTERNAL_OPTIONS" ${ARGN})
  set_property(GLOBAL PROPERTY B70_OCLOC_ARGS_${NAME} "${ARGN}")
  get_filename_component(src "${K_SOURCE}" ABSOLUTE)
  file(RELATIVE_PATH src "${B70_KERNEL_SRC_DIR}" "${src}")
  string(REPLACE ";" " " d "${K_DEFINES}")
  string(REPLACE ";" " " o "${K_OPTIONS}")
  if(K_INTERNAL_OPTIONS)
    string(REPLACE ";" " " io "${K_INTERNAL_OPTIONS}")
    string(APPEND o " -internal_options ${io}")
  endif()
  # An option naming a path inside the tree (an -I<src/kernels/...>) is the same command line in every
  # checkout: spell the tree's root as <tree>, so two trees compare by what they build, not where they sit.
  string(REPLACE "${_kc_tree}" "<tree>" o "${o}")
  file(APPEND ${CMAKE_BINARY_DIR}/kernels.txt "${NAME} | ${src} | ${d} | ${o}\n")
  add_custom_target(kernel_${NAME})   # the TARGET guards and b70_variant's builder check see it
endfunction()
file(WRITE ${CMAKE_BINARY_DIR}/kernels.txt "")
include(${TREE}/cmake/kernel_table.cmake)   # b70_variant (the variant tables), after the stub
add_subdirectory(${TREE}/src/kernels kernels)
