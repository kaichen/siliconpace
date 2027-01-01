function(flash_test name source)
    add_executable(${name} ${source})
    target_link_libraries(${name} PRIVATE siliconpace_core)
    target_compile_definitions(${name} PRIVATE FLASH_ROOT="${PROJECT_SOURCE_DIR}")
    add_test(NAME ${name} COMMAND ${name} ${ARGN})
    set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
endfunction()

flash_test(gguf_contract gguf_contract.cpp)
flash_test(tokenizer_and_join tokenizer_and_join.cpp)
flash_test(metal_numerics metal_numerics.mm "${CMAKE_CURRENT_BINARY_DIR}/shader-cache")
target_include_directories(metal_numerics PRIVATE "${PROJECT_BINARY_DIR}/generated")
flash_test(export_contract export_contract.cpp)
flash_test(ane_queue ane_queue.cpp)
flash_test(pace_policy pace.cpp)
enable_language(C)
add_executable(pace_c pace.c)
target_link_libraries(pace_c PRIVATE siliconpace_pace)
add_test(NAME pace_c COMMAND pace_c)
add_test(NAME pace_abi COMMAND Python3::Interpreter -B
    "${CMAKE_CURRENT_SOURCE_DIR}/pace_abi.py" $<TARGET_FILE:siliconpace_pace>)
flash_test(ane_marginal ane_marginal.cpp)
flash_test(ane_profile ane_profile.cpp)
flash_test(ane_package ane_package.cpp)
flash_test(chunker_s2 chunker_s2.cpp)
add_test(NAME ane_cache_publish COMMAND Python3::Interpreter -B "${CMAKE_CURRENT_SOURCE_DIR}/ane_cache_publish.py")
add_executable(ane_encoder_check ane_encoder_check.mm)
target_link_libraries(ane_encoder_check PRIVATE siliconpace_core)
add_test(NAME media_decode COMMAND Python3::Interpreter -B
    "${CMAKE_CURRENT_SOURCE_DIR}/media_decode.py" $<TARGET_FILE:pacetranscribe>)
add_test(NAME no_net_contract COMMAND Python3::Interpreter -B
    "${CMAKE_CURRENT_SOURCE_DIR}/no_net_contract.py"
    $<TARGET_FILE:pacetranscribe> $<TARGET_FILE:pacespeech> "${PROJECT_SOURCE_DIR}")
set_tests_properties(no_net_contract PROPERTIES RUN_SERIAL TRUE TIMEOUT 120)
add_test(NAME export_cli COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/export_cli.py" $<TARGET_FILE:pacetranscribe> "${PROJECT_SOURCE_DIR}")
set_tests_properties(export_cli PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
set_tests_properties(metal_numerics PROPERTIES RUN_SERIAL TRUE)

set(REF "${PROJECT_SOURCE_DIR}/third_party/CrispASR")
if(EXISTS "${REF}/build/src/libcrispasr.dylib")
    set(CUTS "${CMAKE_CURRENT_BINARY_DIR}/reference_chunks.inc")
    add_custom_command(OUTPUT "${CUTS}" COMMAND Python3::Interpreter
        "${CMAKE_CURRENT_SOURCE_DIR}/reference_chunks.py" "${REF}/src/cohere_v2.cpp" "${CUTS}"
        DEPENDS reference_chunks.py "${REF}/src/cohere_v2.cpp")
    flash_test(audio_frontend audio_frontend.mm)
    target_sources(audio_frontend PRIVATE "${CUTS}")
    target_include_directories(audio_frontend PRIVATE "${REF}/src" "${CMAKE_CURRENT_BINARY_DIR}")
    target_link_libraries(audio_frontend PRIVATE "${REF}/build/src/libcrispasr.dylib")
    flash_test(decoder_parity decoder_parity.mm "${CMAKE_CURRENT_BINARY_DIR}/shader-cache")
    target_include_directories(decoder_parity PRIVATE "${REF}/src")
    target_link_libraries(decoder_parity PRIVATE "${REF}/build/src/libcrispasr.dylib")
    set_tests_properties(audio_frontend decoder_parity PROPERTIES RUN_SERIAL TRUE)
endif()

if(EXISTS "${REF}/build/ggml/src/libggml.dylib")
    target_link_libraries(metal_numerics PRIVATE "${REF}/build/ggml/src/libggml-base.dylib")
    target_include_directories(metal_numerics PRIVATE "${REF}/ggml/include")
    target_compile_definitions(metal_numerics PRIVATE FLASH_HAS_GGML_ORACLE=1)
    add_executable(bench_kernels bench_kernels.mm)
    target_link_libraries(bench_kernels PRIVATE siliconpace_core
        "${REF}/build/ggml/src/libggml.dylib" "${REF}/build/ggml/src/libggml-base.dylib")
    target_include_directories(bench_kernels PRIVATE "${REF}/ggml/include")
endif()

add_executable(speech_numerics speech_numerics.cpp
    ../src/speech/noise.cpp ../src/speech/wave.cpp)
target_include_directories(speech_numerics PRIVATE ../src/speech)
target_link_libraries(speech_numerics PRIVATE ${ACCELERATE})
add_test(NAME speech_numerics COMMAND speech_numerics)

add_executable(speech_metal_numerics speech_metal_numerics.mm
    ../src/speech/metal.mm ../src/model/gguf.cpp)
target_include_directories(speech_metal_numerics PRIVATE
    ../src ../src/speech "${CMAKE_BINARY_DIR}/generated")
target_compile_options(speech_metal_numerics PRIVATE -fobjc-arc -Wall -Wextra)
target_link_libraries(speech_metal_numerics PRIVATE ${FOUNDATION} ${METAL})
add_test(NAME speech_metal_numerics COMMAND speech_metal_numerics)
set_tests_properties(speech_metal_numerics PROPERTIES RUN_SERIAL TRUE)

add_test(NAME pacespeech_fetch COMMAND Python3::Interpreter -B "${CMAKE_CURRENT_SOURCE_DIR}/test_fetch_ming_tts.py")
# The native speech CLI and worker run offline. Missing local weights skip
# this integration check without installing dependencies or fetching anything.
add_test(NAME pacespeech_runtime COMMAND Python3::Interpreter -B
    "${CMAKE_CURRENT_SOURCE_DIR}/test_speech_native.py" $<TARGET_FILE:pacespeech>
    "${PROJECT_SOURCE_DIR}/models/ming-3.0-tts-0.5b")
set_tests_properties(pacespeech_runtime PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 210)

foreach(mode missing runtime)
    add_test(NAME translate_${mode} COMMAND Python3::Interpreter -B
        "${CMAKE_CURRENT_SOURCE_DIR}/test_pacetranslate.py" $<TARGET_FILE:pacetranslate> ${mode})
    set_tests_properties(translate_${mode} PROPERTIES WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
        SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)
endforeach()

add_executable(translate_metal translate_metal.mm ../src/translate/metal.mm)
target_include_directories(translate_metal PRIVATE ../src/translate "${PROJECT_BINARY_DIR}/src/translate")
target_compile_options(translate_metal PRIVATE -fobjc-arc -Wall -Wextra)
target_link_libraries(translate_metal PRIVATE ${FOUNDATION} ${METAL})
add_test(NAME translate_metal COMMAND translate_metal)
set_tests_properties(translate_metal PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
