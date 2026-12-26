cmake_minimum_required(VERSION 3.22)
set(CMAKE_OSX_ARCHITECTURES arm64 CACHE STRING "SiliconPace target architecture")
project(SiliconPace
    DESCRIPTION "On-device AI tools for Apple silicon"
    HOMEPAGE_URL "https://github.com/kaichen/siliconpace"
    LANGUAGES CXX OBJCXX)
if(NOT APPLE OR NOT CMAKE_OSX_ARCHITECTURES STREQUAL "arm64")
    message(FATAL_ERROR "SiliconPace requires arm64 macOS")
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
find_library(APPKIT AppKit REQUIRED)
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

set(COREML_FILES tools/coreml/cache_encoder.py tools/coreml/export_encoder_v2.py
    tools/coreml/export_encoder.py tools/coreml/pyproject.toml tools/coreml/uv.lock scripts/convert_full_gguf.py)
set(COREML_HEADER "${CMAKE_CURRENT_BINARY_DIR}/generated/coreml_export.hpp")
add_custom_command(OUTPUT "${COREML_HEADER}"
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed-coreml.py"
        "${CMAKE_CURRENT_SOURCE_DIR}" "${COREML_HEADER}" ${COREML_FILES}
    DEPENDS ${COREML_FILES} cmake/embed-coreml.py
    VERBATIM)

# One implementation for the standalone CLI and the ctypes library.
add_library(pace_objects OBJECT src/pace/pace.mm)
target_include_directories(pace_objects PRIVATE src include)
target_compile_options(pace_objects PRIVATE -fobjc-arc -fvisibility=hidden -Wall -Wextra)
add_library(siliconpace_pace SHARED $<TARGET_OBJECTS:pace_objects>)
# Use CMake's C++ shared-library rule to emit an @rpath install name.
set_target_properties(siliconpace_pace PROPERTIES LINKER_LANGUAGE CXX)
target_include_directories(siliconpace_pace PUBLIC include)
target_link_libraries(siliconpace_pace PRIVATE ${FOUNDATION} ${APPKIT})

add_library(siliconpace_core STATIC
    $<TARGET_OBJECTS:pace_objects>
    src/model/gguf.cpp src/model/cohere.cpp src/model/tokenizer.cpp
    src/audio/pcm.mm src/audio/chunker.cpp src/audio/mel.mm
    src/metal/device.mm src/metal/pipelines.mm src/metal/arena.mm
    src/metal/encoder.mm src/metal/decoder.mm src/ane/encoder.mm src/ane/package.mm
    src/output/writers.cpp src/bench/counters.mm src/engine.mm "${EMBEDDED}" "${COREML_HEADER}")
target_compile_definitions(siliconpace_core PRIVATE ACCELERATE_NEW_LAPACK)
target_include_directories(siliconpace_core PUBLIC src include PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_compile_options(siliconpace_core PUBLIC $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>
    PRIVATE -Wall -Wextra -ffp-contract=off $<$<CONFIG:Release>:-O3>)
target_link_libraries(siliconpace_core PUBLIC ${FOUNDATION} ${APPKIT} ${METAL} ${ACCELERATE} ${COREML})
add_executable(pacetranscribe apps/pacetranscribe/main.cpp)
target_link_libraries(pacetranscribe PRIVATE siliconpace_core)

# Keep the speech runtime optional. The launcher resolves its source tree
# and only prepares its isolated MLX environment when invoked.
add_custom_target(pacespeech ALL
    DEPENDS siliconpace_pace
    COMMAND "${CMAKE_COMMAND}" -E create_symlink
            "${CMAKE_CURRENT_SOURCE_DIR}/apps/pacespeech/launch"
            "${CMAKE_CURRENT_BINARY_DIR}/pacespeech"
    VERBATIM)

# Native app packaging is opt-in. Runtime dependencies and models stay out of Git.
add_custom_target(siliconpace_mac
    DEPENDS pacetranscribe siliconpace_pace
    COMMAND Python3::Interpreter -B "${CMAKE_CURRENT_SOURCE_DIR}/apps/macos/Tools/build.py"
            "${CMAKE_CURRENT_BINARY_DIR}"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    USES_TERMINAL VERBATIM)

include(CTest)
if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
