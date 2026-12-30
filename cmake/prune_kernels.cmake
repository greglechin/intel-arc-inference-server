# Removes every <DIR>/*.bin whose name is not in MANIFEST (the names this configuration declares, CMakeLists.txt), so
# a build directory holds exactly the binaries a clean build makes: a .bin left by a removed CMake line would otherwise
# stay loadable here while the release image, built clean, lacks it.
#   cmake -DDIR=<build>/kernels -DMANIFEST=<build>/kernel_manifest.txt -P prune_kernels.cmake
file(STRINGS "${MANIFEST}" _names)
foreach(_n IN LISTS _names)
  set("_declared_${_n}" 1)
endforeach()
file(GLOB _bins "${DIR}/*.bin")
foreach(_b IN LISTS _bins)
  get_filename_component(_n "${_b}" NAME_WLE)
  if(NOT DEFINED "_declared_${_n}")
    file(REMOVE "${_b}")
    message(STATUS "removed ${_n}.bin: no CMake line declares it")
  endif()
endforeach()
# kernels.list, which the kernel_list target writes where every binary is built, loses the same names; a build of a few
# targets leaves it otherwise.
if(EXISTS "${DIR}/kernels.list")
  file(STRINGS "${DIR}/kernels.list" _listed)
  set(_kept "")
  foreach(_n IN LISTS _listed)
    if(DEFINED "_declared_${_n}")
      string(APPEND _kept "${_n}\n")
    endif()
  endforeach()
  file(WRITE "${DIR}/kernels.list" "${_kept}")
endif()
