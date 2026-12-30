# Which request holds a place and what its callbacks are told (mqb_scheduler.h), over copies of the model as
# mqb::serve::ServedCopy: the rounds are Berghain's, the chats' store b70_mqb_mnemosyne's.
add_library(b70_mqb_scheduler STATIC mqb_scheduler.cc session_past.cc)
target_include_directories(b70_mqb_scheduler PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_mqb_scheduler PUBLIC b70_sessions b70_mqb_berghain b70_mqb_mnemosyne b70_third_party_json)
