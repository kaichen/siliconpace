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
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders" "${EMBEDDED}" --precompile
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

# Non-system containers are unpacked inside the isolated reader. No network,
# external players, or video decoders are needed at runtime.
set(CONTAINERS "${CMAKE_CURRENT_SOURCE_DIR}/src/audio/containers")
set(TRACK_LIB "${CMAKE_CURRENT_BINARY_DIR}/containers/release/libpacecontainers.a")
add_custom_command(OUTPUT "${TRACK_LIB}"
    COMMAND "${CMAKE_COMMAND}" -E env --unset=MAKEFLAGS --unset=MFLAGS cargo build --locked --release
            --manifest-path "${CONTAINERS}/Cargo.toml"
            --target-dir "${CMAKE_CURRENT_BINARY_DIR}/containers"
    DEPENDS "${CONTAINERS}/Cargo.toml" "${CONTAINERS}/Cargo.lock"
            "${CONTAINERS}/src/lib.rs" "${CONTAINERS}/src/matroska.rs"
            "${CONTAINERS}/src/avi.rs" "${CONTAINERS}/src/wma.rs" VERBATIM)
add_custom_target(pacecontainers DEPENDS "${TRACK_LIB}")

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
add_dependencies(siliconpace_core pacecontainers)
target_link_libraries(siliconpace_core PUBLIC "${TRACK_LIB}" "-framework AudioToolbox"
    "-framework AVFoundation" "-framework CoreMedia" "-framework Security")
add_executable(pacetranscribe apps/pacetranscribe/main.cpp)
target_link_libraries(pacetranscribe PRIVATE siliconpace_core)
target_link_options(pacetranscribe PRIVATE -Wl,-dead_strip)

# Compile the Ming kernels with Metal on the target GPU. Only these dedicated
# kernels ship with the executable, no prebuilt general-purpose shader library.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/speech/linear.metal src/speech/ops.metal)
file(READ "src/speech/linear.metal" SPEECH_LINEAR)
file(READ "src/speech/ops.metal" SPEECH_OPS)
configure_file(src/speech/shaders.hpp.in generated/speech_shaders.hpp @ONLY)
set(MING_HEADER "${CMAKE_CURRENT_BINARY_DIR}/generated/ming_manifest.hpp")
add_custom_command(OUTPUT "${MING_HEADER}"
    COMMAND Python3::Interpreter -B "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed-ming.py"
            "${CMAKE_CURRENT_SOURCE_DIR}" "${MING_HEADER}"
    DEPENDS cmake/embed-ming.py scripts/fetch_ming_tts.py VERBATIM)
add_executable(pacespeech $<TARGET_OBJECTS:pace_objects> "${MING_HEADER}"
    apps/pacespeech/main.mm src/speech/prepare.mm src/speech/prompt.mm src/speech/metal.mm
    src/speech/model.mm src/speech/noise.cpp src/speech/wave.cpp src/model/gguf.cpp)
target_include_directories(pacespeech PRIVATE include src src/speech "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_compile_options(pacespeech PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>
    -Wall -Wextra $<$<CONFIG:Release>:-O3>)
target_link_libraries(pacespeech PRIVATE ${FOUNDATION} ${APPKIT} ${METAL} ${ACCELERATE})
target_link_options(pacespeech PRIVATE -Wl,-dead_strip)

# AudioToolbox decodes MP3. Build just LAME's encoder from pinned source.
include(ExternalProject)
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()
set(MP3_PREFIX "${CMAKE_CURRENT_BINARY_DIR}/mp3")
ExternalProject_Add(pace_mp3
    EXCLUDE_FROM_ALL TRUE
    URL "https://downloads.sourceforge.net/project/lame/lame/4.0/lame-4.0.tar.gz"
    URL_HASH SHA256=3df5124d5ad3a98312ffd7ba6a9b36230e4f8a3e66d3ce0f425e336c32d216eb
    PREFIX "${MP3_PREFIX}"
    BUILD_IN_SOURCE TRUE
    CONFIGURE_COMMAND "${CMAKE_COMMAND}" -E env ac_cv_prog_cc_c23=no CC=/usr/bin/clang
        "CFLAGS=-Os -std=gnu17 -arch arm64 -mmacosx-version-min=15.0 -Wno-implicit-function-declaration"
        <SOURCE_DIR>/configure --disable-decoder --disable-frontend --disable-shared --enable-static
        --disable-dependency-tracking "--prefix=${MP3_PREFIX}"
    BUILD_COMMAND /usr/bin/make -j4 -C libmp3lame
    INSTALL_COMMAND "${CMAKE_COMMAND}" -E make_directory <INSTALL_DIR>/lib <INSTALL_DIR>/include/lame
        COMMAND "${CMAKE_COMMAND}" -E copy <SOURCE_DIR>/libmp3lame/.libs/libmp3lame.a <INSTALL_DIR>/lib/
        COMMAND "${CMAKE_COMMAND}" -E copy <SOURCE_DIR>/include/lame.h <INSTALL_DIR>/include/lame/
        COMMAND "${CMAKE_COMMAND}" -E copy <SOURCE_DIR>/COPYING <SOURCE_DIR>/LICENSE <INSTALL_DIR>/
    BUILD_BYPRODUCTS "${MP3_PREFIX}/lib/libmp3lame.a"
    LOG_CONFIGURE TRUE LOG_BUILD TRUE LOG_OUTPUT_ON_FAILURE TRUE)

# Build the server only when requested. SwiftPM locks the HTTP parser and
# transport dependencies, and writes all build products under the CMake tree.
set(PACEAPI_SCRATCH "${CMAKE_CURRENT_BINARY_DIR}/paceapi-swift")
add_custom_target(paceapi
    DEPENDS pacetranscribe pacespeech pacetranslate pace_mp3
    COMMAND "${CMAKE_COMMAND}" -E env "LAME_ROOT=${MP3_PREFIX}" xcrun swift build --package-path "${CMAKE_CURRENT_SOURCE_DIR}/apps/paceapi"
            --scratch-path "${PACEAPI_SCRATCH}" --only-use-versions-from-resolved-file
            -c release -Xswiftc -Osize --product paceapi
    COMMAND "${CMAKE_COMMAND}" -E copy "${PACEAPI_SCRATCH}/release/paceapi" paceapi.staged
    COMMAND /usr/bin/strip -x paceapi.staged
    COMMAND /usr/bin/codesign --force --sign - paceapi.staged
    COMMAND "${CMAKE_COMMAND}" -E rename paceapi.staged paceapi
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
    USES_TERMINAL VERBATIM)

# Native app packaging is opt-in. Runtime dependencies and models stay out of Git.
add_custom_target(siliconpace_mac
    DEPENDS paceapi
    COMMAND "${CMAKE_COMMAND}" -E env --unset=MAKEFLAGS --unset=MFLAGS "$<TARGET_FILE:Python3::Interpreter>" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/apps/macos/Tools/build.py"
            "${CMAKE_CURRENT_BINARY_DIR}"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    USES_TERMINAL VERBATIM)

include(CTest)
add_subdirectory(src/translate)
if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
