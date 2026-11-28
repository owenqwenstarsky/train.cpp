add_executable(traincpp-tests
    test_main.cpp
    support.cpp
    test_forward.cpp
    test_grad.cpp
    test_model.cpp
    test_data.cpp
    test_train.cpp
    test_ops.cpp
)

target_include_directories(traincpp-tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party/doctest
)
target_link_libraries(traincpp-tests PRIVATE traincpp traincpp-tiny)
# the real Qwen3.5 chat template, for the tool calling tests
target_compile_definitions(traincpp-tests PRIVATE
    TRAINCPP_QWEN35_TEMPLATE="${PROJECT_SOURCE_DIR}/third_party/llama.cpp/models/templates/Qwen3.5-4B.jinja")
if (NOT MSVC)
    target_compile_options(traincpp-tests PRIVATE -Wall -Wextra -Wno-unused-parameter -Werror)
endif()

foreach (suite model data forward grad train ops)
    add_test(NAME ${suite} COMMAND traincpp-tests --test-suite=${suite})
endforeach()

add_test(NAME cli COMMAND ${CMAKE_COMMAND}
    -DMAKE_TINY=$<TARGET_FILE:make-tiny-model>
    -DTRAINCPP=$<TARGET_FILE:traincpp-cli>
    -DDATA=${CMAKE_CURRENT_SOURCE_DIR}/data/chat.jsonl
    -DAGENTIC_DATA=${CMAKE_CURRENT_SOURCE_DIR}/data/agentic.jsonl
    -DQWEN35_TEMPLATE=${PROJECT_SOURCE_DIR}/third_party/llama.cpp/models/templates/Qwen3.5-4B.jinja
    -DWORK=${CMAKE_CURRENT_BINARY_DIR}/cli-test
    -P ${CMAKE_CURRENT_SOURCE_DIR}/cli_test.cmake)
