# How a model's chats are written and its answers read (format.h): the frame of the output parsers, a tool's schema over a
# call's arguments, the grammar of a constrained answer, the loop guard, and the dialects several models write. Host only.
add_library(b70_mqb_chat STATIC format.cc grammar.cc loop_guard.cc opener.cc parser.cc replies.cc schema_rules.cc
                                structured_output.cc types.cc dialects/qwen_xml.cc)
target_include_directories(b70_mqb_chat PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_mqb_chat PUBLIC b70_third_party_json)
