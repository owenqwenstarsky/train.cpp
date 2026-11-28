add_library(traincpp-tiny STATIC tiny-model/tiny_model.cpp)
target_include_directories(traincpp-tiny PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/tiny-model)
target_link_libraries(traincpp-tiny PUBLIC ggml)

add_executable(make-tiny-model tiny-model/main.cpp)
target_link_libraries(make-tiny-model PRIVATE traincpp-tiny)

add_executable(traincpp-cli traincpp/main.cpp)
set_target_properties(traincpp-cli PROPERTIES OUTPUT_NAME traincpp)
target_link_libraries(traincpp-cli PRIVATE traincpp)

foreach (t traincpp-tiny make-tiny-model traincpp-cli)
    if (NOT MSVC)
        target_compile_options(${t} PRIVATE -Wall -Wextra -Wno-unused-parameter -Werror)
    endif()
endforeach()
