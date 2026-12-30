# Media input for every model (mqb/media_tower/media.h): the flow a file goes through on its way to rows of a prompt, the
# placing of the rows, and the start's checks and sums (start.h); remote/ is the same flow in a process of its own
# (b70-visiond, docs/20-vision-sidecar.md): the socket's framing, the daemon's body, the client and the rules of starting
# it. A model's side of it is its mqb::media_tower::Units.
add_library(b70_mqb_media_tower STATIC engine.cc place.cc start.cc remote/protocol.cc remote/client.cc remote/daemon.cc
            remote/process.cc remote/remote.cc)
target_include_directories(b70_mqb_media_tower PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_mqb_media_tower PUBLIC b70_l0 b70_third_party_json PRIVATE b70_mqb_loader b70_mqb_media_image)
# What the towers of both kinds share: the reading of a tower's config.json and its name (config.cc), its weights as a
# table of the loader (weights.cc).
add_library(b70_mqb_media_tower_parts STATIC config.cc weights.cc)
target_include_directories(b70_mqb_media_tower_parts PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_mqb_media_tower_parts PUBLIC b70_mqb_loader b70_l0 PRIVATE b70_mqb_mnemosyne)
add_subdirectory(image)
add_subdirectory(audio)
