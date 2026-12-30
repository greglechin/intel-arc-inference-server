# The one loader (docs/13-loader.md): a model's table of weights resolved against its checkpoint (table.h), and the
# process that reads, packs and sends what it says (load.h). encodings/ is what files hold, forms/ what kernels read,
# makings/ the arithmetic between them.
find_package(Threads REQUIRED)
add_library(b70_mqb_loader STATIC safetensors.cc snapshot.cc trained_context.cc checkpoint.cc table.cc pack.cc load.cc cache.cc
            encodings/gptq.cc forms/int8_rows.cc)
target_include_directories(b70_mqb_loader PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_mqb_loader PUBLIC b70_l0 Threads::Threads)
