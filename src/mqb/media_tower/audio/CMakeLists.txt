# Sound on the host: decoding (WAV, MP3, FLAC), the resampler, the spectrum. No device code.
add_library(b70_mqb_media_audio STATIC decode.cc resample.cc log_mel.cc dr_libs.cc)
target_include_directories(b70_mqb_media_audio PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_mqb_media_audio PRIVATE b70_third_party_dr_libs)
# What a tower for sound shares: a model's side of clips on the host (units.cc) and the encoder on its card (encoder.cc).
add_library(b70_mqb_media_audio_tower STATIC units.cc encoder.cc)
target_include_directories(b70_mqb_media_audio_tower PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_mqb_media_audio_tower PUBLIC b70_mqb_media_audio b70_mqb_media_tower_parts b70_prefill_host b70_l0)
b70_target_kernel_dir(b70_mqb_media_audio_tower)
