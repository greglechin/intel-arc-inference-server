# The rounds of all requests on one copy of a model: prices, plan, prompt calls, drafts, what each request keeps.
# Host only: the cards, the drafters and the prompt pass are interfaces (parts.h).
add_library(b70_mqb_berghain STATIC book.cc copy.cc planner.cc reader.cc round.cc prompt_lookup.cc)
target_include_directories(b70_mqb_berghain PUBLIC ${CMAKE_SOURCE_DIR}/src)
