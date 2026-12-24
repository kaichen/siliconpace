cmake_minimum_required(VERSION 3.22)
set(CMAKE_OSX_ARCHITECTURES arm64 CACHE STRING "FlashASR target architecture")
project(FlashASR LANGUAGES CXX OBJCXX)
if(NOT APPLE OR NOT CMAKE_OSX_ARCHITECTURES STREQUAL "arm64")
    message(FATAL_ERROR "FlashASR requires arm64 macOS")
endif()
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_library(FOUNDATION Foundation REQUIRED)
find_library(METAL Metal REQUIRED)
find_library(ACCELERATE Accelerate REQUIRED)
find_library(COREML CoreML REQUIRED)
file(GLOB SHADERS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.metal")
set(EMBEDDED "${CMAKE_CURRENT_BINARY_DIR}/generated/shaders.hpp")
add_custom_command(OUTPUT "${EMBEDDED}"
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed-shaders.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders" "${EMBEDDED}"
    DEPENDS ${SHADERS} src/metal/abi.h cmake/embed-shaders.py
    VERBATIM)

add_library(flashasr_core STATIC
    src/model/gguf.cpp src/model/cohere.cpp src/model/tokenizer.cpp
    src/audio/pcm.mm src/audio/chunker.cpp src/audio/mel.mm
    src/metal/device.mm src/metal/pipelines.mm src/metal/arena.mm
    src/metal/encoder.mm src/metal/decoder.mm src/ane/encoder.mm
    src/output/writers.cpp src/bench/counters.mm src/engine.mm "${EMBEDDED}")
target_compile_definitions(flashasr_core PRIVATE ACCELERATE_NEW_LAPACK)
target_include_directories(flashasr_core PUBLIC src PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_compile_options(flashasr_core PUBLIC $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>
    PRIVATE -Wall -Wextra -ffp-contract=off $<$<CONFIG:Release>:-O3>)
target_link_libraries(flashasr_core PUBLIC ${FOUNDATION} ${METAL} ${ACCELERATE} ${COREML})
add_executable(flashasr src/main.cpp)
target_link_libraries(flashasr PRIVATE flashasr_core)

include(CTest)
if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
