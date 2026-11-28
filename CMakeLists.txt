cmake_minimum_required(VERSION 3.21)

project(traincpp VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(TRAINCPP_METAL        "traincpp: enable the Metal backend" ${APPLE})
option(TRAINCPP_BUILD_TESTS  "traincpp: build tests"              ON)
option(TRAINCPP_BUILD_TOOLS  "traincpp: build the CLI and tools"  ON)
option(TRAINCPP_SANITIZE     "traincpp: build with ASan + UBSan"  OFF)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

if (TRAINCPP_SANITIZE)
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined)
endif()

#
# third party: llama.cpp (ggml with the training patches, libllama for the vocabulary, common for chat templates)
#

set(BUILD_SHARED_LIBS        OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON       ON  CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS        OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS        OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES     OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER       OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP          OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_UI           OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL            OFF CACHE BOOL "" FORCE)
set(LLAMA_SUBPROCESS         OFF CACHE BOOL "" FORCE)
set(LLAMA_ALL_WARNINGS       OFF CACHE BOOL "" FORCE)
set(GGML_BLAS                OFF CACHE BOOL "" FORCE)
set(GGML_METAL               ${TRAINCPP_METAL} CACHE BOOL "" FORCE)
set(GGML_METAL_EMBED_LIBRARY ${TRAINCPP_METAL} CACHE BOOL "" FORCE)

add_subdirectory(third_party/llama.cpp EXCLUDE_FROM_ALL)

#
# libtraincpp
#

add_library(traincpp STATIC
    src/core/backend.cpp
    src/core/log.cpp
    src/core/util.cpp
    src/gguf/model_file.cpp
    src/arch/registry.cpp
    src/arch/qwen35.cpp
    src/lora/lora.cpp
    src/train/graph.cpp
    src/train/trainer.cpp
    src/train/memory_estimate.cpp
    src/train/audit.cpp
    src/data/tokenizer.cpp
    src/data/dataset.cpp
    src/data/batcher.cpp
    src/model.cpp
)

target_include_directories(traincpp
    PUBLIC  ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(traincpp PUBLIC ggml llama llama-common)

if (MSVC)
    target_compile_options(traincpp PRIVATE /W4)
else()
    target_compile_options(traincpp PRIVATE -Wall -Wextra -Wpedantic -Wno-unused-parameter -Werror)
endif()

if (TRAINCPP_METAL)
    target_compile_definitions(traincpp PUBLIC TRAINCPP_METAL=1)
endif()

#
# tools and tests
#

if (TRAINCPP_BUILD_TOOLS)
    add_subdirectory(tools)
endif()

if (TRAINCPP_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
