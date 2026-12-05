find_package(Threads REQUIRED)

llama_add_compile_flags()

# Optional args:
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build source)
    set(options)
    set(oneValueArgs)
    set(multiValueArgs LINK)
    cmake_parse_arguments(LLAMA_BUILD "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_BUILD_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_BUILD_LINK)
        set(LLAMA_BUILD_LINK llama-common)
    endif()

    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_BUILD_LINK})
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
endfunction()

function(llama_test target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    set(TEST_TARGET ${target})

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

function(llama_test_cmd target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND ${target}
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# Builds and runs a test source file.
# Optional args:
# - NAME: name of the executable & test target (defaults to the source file name without extension)
# - LABEL: label for the test (defaults to main)
# - ARGS: arguments to pass to the test executable
# - WORKING_DIRECTORY
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build_and_test source)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS LINK)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_TEST_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_TEST_LINK)
        set(LLAMA_TEST_LINK llama-common)
    endif()

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_TEST_LINK})

    add_test(
        NAME ${TEST_TARGET}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_TARGET} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# build test-tokenizer-0 target once and add many tests
llama_build(test-tokenizer-0.cpp)

llama_test(test-tokenizer-0 NAME test-tokenizer-0-bert-bge        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-bert-bge.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-command-r       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-command-r.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-coder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-coder.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-llm    LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-llm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-falcon          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gemma-4         LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gemma-4.gguf --check-decode)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gpt-2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-bpe       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-spm       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-mpt             LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-phi-3           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-phi-3.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen35          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen35.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-refact          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-starcoder       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

if (NOT WIN32)
    set(LLAMA_TEST_VOCABS_REVISION "2c9db6cf7f8f6f80ec1c13e0cd5016c5a96de1c6" CACHE STRING
        "Vocabulary fixtures matching this fork's upstream tokenizer baseline")
    llama_test_cmd(
        ${CMAKE_CURRENT_SOURCE_DIR}/test-tokenizers-repo.sh
        NAME test-tokenizers-ggml-vocabs
        LABEL behavior
        WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
        ARGS https://huggingface.co/ggml-org-dev/vocabs ${PROJECT_SOURCE_DIR}/models/ggml-vocabs
    )
    set_property(TEST test-tokenizers-ggml-vocabs PROPERTY ENVIRONMENT
        "LLAMA_TEST_VOCABS_REVISION=${LLAMA_TEST_VOCABS_REVISION}")
endif()

if (LLAMA_LLGUIDANCE)
    llama_build_and_test(test-grammar-llguidance.cpp  LABEL "main behavior"  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
endif ()

# llama_context state tests: KV and recurrent state save, load, copy, rollback
set(LLAMA_CONTEXT_TEST_SRC
    test-llama-context.cpp
    llama-context/cases-kv.cpp
    llama-context/cases-rs.cpp
    llama-context/test-case.cpp
    llama-context/test-log.cpp
    llama-context/test-runner.cpp
    llama-context/test-util.cpp
)
llama_build(${LLAMA_CONTEXT_TEST_SRC})

llama_build_and_test(test-context-group-exports.cpp)
target_include_directories(test-context-group-exports PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/ggml/src)

if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    # these tests are disabled on Windows because they use internal functions not exported with LLAMA_API (when building with shared libraries)
    llama_build_and_test(test-unicode.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-sampling.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-speculative.cpp)
    llama_build_and_test(test-reasoning-budget.cpp  LABEL behavior)
    llama_build_and_test(test-grammar-parser.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-grammar-integration.cpp  LABEL behavior)
    llama_build_and_test(test-llama-grammar.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-batch-alloc.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-kv-cache.cpp LABEL behavior)
    target_include_directories(test-kv-cache PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-backend-memory.cpp)
    llama_build_and_test(test-kv-stream-positions.cpp)
    llama_build_and_test(test-kv-stream-tile-resume.cpp)
    llama_build_and_test(test-context-memory.cpp)
    llama_build_and_test(test-kv-stream-attention-plan.cpp)
    llama_build_and_test(test-kv-stream-binding.cpp)
    llama_build_and_test(test-kv-stream-block.cpp)
    llama_build_and_test(test-kv-stream-capture.cpp)
    llama_build_and_test(test-kv-stream-content.cpp)
    llama_build_and_test(test-kv-stream-context.cpp)
    if (GGML_CUDA)
        add_executable(test-cuda-graph-types test-cuda-graph-types.cpp)
        target_link_libraries(test-cuda-graph-types PRIVATE ggml)
        llama_test(test-cuda-graph-types)
        set_tests_properties(test-cuda-graph-types PROPERTIES SKIP_RETURN_CODE 77)
        llama_build_and_test(test-kv-stream-copy-init.cpp)
        target_link_libraries(test-kv-stream-copy-init PRIVATE CUDA::cudart)
        set_tests_properties(test-kv-stream-copy-init PROPERTIES SKIP_RETURN_CODE 77)
        target_link_libraries(test-kv-stream-copy-init PRIVATE ${CMAKE_DL_LIBS})
        target_compile_definitions(test-kv-stream-copy-init PRIVATE $<$<BOOL:${GGML_CUDA_FA}>:KV_COPY_INIT_MODEL_TEST>)
        if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
            llama_build_and_test(test-cuda-mmq-init.cpp)
            target_link_libraries(test-cuda-mmq-init PRIVATE CUDA::cudart ${CMAKE_DL_LIBS})
            add_test(NAME test-cuda-mmvq-init COMMAND test-cuda-mmq-init --mmvq q2_k)
            add_test(NAME test-cuda-concat-init COMMAND test-cuda-mmq-init --concat)
            add_test(NAME test-cuda-top-k-init COMMAND test-cuda-mmq-init --top-k)
            add_test(NAME test-cuda-binbcast-init COMMAND test-cuda-mmq-init --binbcast)
            set_tests_properties(test-cuda-mmq-init test-cuda-mmvq-init test-cuda-concat-init test-cuda-top-k-init test-cuda-binbcast-init PROPERTIES SKIP_RETURN_CODE 77)
        endif()
    endif()
    llama_build_and_test(test-kv-stream-copy.cpp)
    llama_build_and_test(test-kv-stream-geometry.cpp)
    llama_build_and_test(test-kv-stream-host.cpp)
    if (GGML_CUDA)
        target_link_libraries(test-kv-stream-host PRIVATE ggml-cuda)
        target_compile_definitions(test-kv-stream-host PRIVATE KV_HOST_CUDA_TEST)
    endif()
    llama_build_and_test(test-kv-stream-layer-lease.cpp)
    llama_build_and_test(test-kv-state-layout.cpp)
    llama_build_and_test(test-kv-stream-logical-cache.cpp)
    llama_build_and_test(test-kv-stream-model.cpp)
    if (GGML_CUDA)
        target_link_libraries(test-kv-stream-model PRIVATE ggml-cuda)
        target_compile_definitions(test-kv-stream-model PRIVATE KV_MODEL_CUDA_TEST)
    endif()
    llama_build_and_test(test-kv-stream-mtp-lease.cpp)
    llama_build_and_test(test-kv-stream-partial.cpp)
    llama_build_and_test(test-kv-stream-aggregate.cpp)
    llama_build_and_test(test-kv-stream-policy.cpp)
    llama_build_and_test(test-kv-stream-prefetch.cpp)
    llama_build_and_test(test-kv-stream-producer.cpp)
    llama_build_and_test(test-kv-stream-publication.cpp)
    llama_build_and_test(test-kv-stream-reference.cpp)
    llama_build_and_test(test-kv-stream-resident.cpp)
    llama_build_and_test(test-kv-stream-selection.cpp)
    llama_build_and_test(test-kv-stream-resume.cpp)
    llama_build_and_test(test-kv-stream-session.cpp)
    llama_build_and_test(test-kv-stream-spans.cpp)
    llama_build_and_test(test-kv-stream-tile-dispatch.cpp)
    llama_build_and_test(test-kv-stream-tile.cpp)
    llama_build_and_test(test-kv-stream-transition.cpp)
    llama_build_and_test(test-kv-stream-vector-spans.cpp)
    llama_build_and_test(test-kv-stream-writer.cpp)
    llama_build_and_test(test-memory-activation.cpp)
    llama_build_and_test(test-memory-budget.cpp)
    llama_build_and_test(test-memory-completion-backends.cpp)
    llama_build_and_test(test-memory-completion.cpp)
    llama_build_and_test(test-memory-executor-cuda.cpp)
    llama_build_and_test(test-memory-executor.cpp)
    llama_build_and_test(test-memory-layout.cpp)
    llama_build_and_test(test-memory-phase-owner.cpp)
    llama_build_and_test(test-memory-phase.cpp)
    llama_build_and_test(test-memory-plan.cpp)
    llama_build_and_test(test-memory-recovery.cpp)
    llama_build_and_test(test-memory-recurrent-spill.cpp)
    llama_build_and_test(test-memory-recurrent-provider.cpp)
    llama_build_and_test(test-memory-recurrent-history.cpp)
    llama_build_and_test(test-gdn-replay.cpp)
    llama_build_and_test(test-memory-recurrent-compact.cpp)
    llama_build_and_test(test-memory-requirements.cpp)
    llama_build_and_test(test-memory-transition.cpp)
    llama_build_and_test(test-memory-workspace.cpp)
    if (CMAKE_DL_LIBS)
        target_link_libraries(test-memory-workspace PRIVATE ${CMAKE_DL_LIBS})
    endif()
    set_tests_properties(test-kv-stream-tile test-kv-stream-tile-dispatch PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(test-kv-stream-policy PROPERTIES TIMEOUT 30)
    llama_build_and_test(test-chat.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-chat PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-chat PRIVATE server-context)
    if (LLAMA_BUILD_SERVER)
        llama_build_and_test(test-server-queue.cpp)
        target_link_libraries(test-server-queue PRIVATE server-context)
        llama_build_and_test(test-server-vision.cpp)
        target_link_libraries(test-server-vision PRIVATE server-context)
    endif()
    llama_build_and_test(test-server-component.cpp  LABEL behavior)
    target_include_directories(test-server-component PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-component PRIVATE server-context)
    llama_build_and_test(test-json-schema-to-grammar.cpp  LABEL behavior)

    if (NOT GGML_BACKEND_DL)
        llama_build(test-quantize-stats.cpp)
    endif()

    llama_build(test-gbnf-validator.cpp LINK llama)

    # build test-tokenizer-1-bpe target once and add many tests
    llama_build(test-tokenizer-1-bpe.cpp)

    # TODO: disabled due to slowness
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-aquila     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-aquila.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-falcon     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-2      LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-neox   LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-neox.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-llama-bpe  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf --ignore-merges)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-mpt        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-refact     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-starcoder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

    # build test-tokenizer-1-spm target once and add many tests
    llama_build(test-tokenizer-1-spm.cpp)

    llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-llama-spm  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
    #llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-baichuan  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-baichuan.gguf)

    # llama_build_and_test(test-double-float.cpp) # SLOW

endif()

llama_build(test-llama-archs.cpp)
if (GGML_CPU AND (NOT WIN32 OR NOT BUILD_SHARED_LIBS))
    llama_build(test-fp8.cpp)
    set(FP8_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-fp8")
    file(MAKE_DIRECTORY "${FP8_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-fp8-models LABEL "main behavior backend"
        ARGS -a llama -s 1 -o "${FP8_MODEL_DIR}")
    set_tests_properties(test-generate-fp8-models PROPERTIES FIXTURES_SETUP fp8-models)
    llama_test(test-fp8 NAME test-fp8-requantize LABEL "main behavior backend"
        ARGS --models "${FP8_MODEL_DIR}")
    llama_test(test-fp8 NAME test-fp8-kv LABEL "main behavior backend"
        ARGS --models "${FP8_MODEL_DIR}" --kv)
    set_tests_properties(test-fp8-requantize test-fp8-kv PROPERTIES FIXTURES_REQUIRED fp8-models)
endif()

set(MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models/")
file(MAKE_DIRECTORY "${MODEL_DIR}")

llama_test(
    test-llama-archs
    NAME test-generate-models
    LABEL "main behavior backend"
    ARGS -o "${MODEL_DIR}"
)
set_tests_properties(test-generate-models PROPERTIES
    FIXTURES_SETUP generate-models
)

# Target model for test-speculative-rejection-sampling
set(SPEC_TARGET_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-speculative-models/target")
file(MAKE_DIRECTORY "${SPEC_TARGET_DIR}")
llama_test(
    test-llama-archs
    NAME test-generate-speculative-target
    LABEL main
    ARGS -a llama -s 999 -o "${SPEC_TARGET_DIR}"
)
set_tests_properties(
    test-generate-speculative-target
    PROPERTIES FIXTURES_SETUP speculative-model
)

# To avoid recreating the model use the fixture exclude any option:
# -FA "^speculative-model$"
llama_build_and_test(test-speculative-rejection-sampling.cpp ARGS
    -m "${SPEC_TARGET_DIR}/llama-dense.gguf")
set_tests_properties(test-speculative-rejection-sampling PROPERTIES FIXTURES_REQUIRED speculative-model)

# Test context state handling across all architectures, using the generated dummy models
llama_test(
    test-llama-context
    LABEL "main behavior backend"
    ARGS --models "${MODEL_DIR}"
)
# abort on graph reallocations that the initial reserve should have covered
set_tests_properties(test-llama-context PROPERTIES
    FIXTURES_REQUIRED generate-models
    ENVIRONMENT "GGML_SCHED_DEBUG_REALLOC=1"
)

llama_build(test-fusion.cpp)

llama_build_and_test(test-chat-peg-parser.cpp peg-parser/simple-tokenize.cpp  LABEL behavior)
llama_build_and_test(test-jinja.cpp  LABEL behavior)
llama_test(test-jinja  NAME test-jinja-py  ARGS -py  LABEL "python behavior")
llama_test_cmd(python3
    NAME test-conversion-fp8
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_conversion_fp8.py -v
)
llama_test_cmd(python3
    NAME test-kv-cache-scales
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_kv_cache_scales.py -v
)
llama_build_and_test(test-json-schema.cpp  LABEL behavior)
llama_build_and_test(test-chat-auto-parser.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-chat-template.cpp  LABEL behavior)
# debug tool for chat template differential analysis (not registered as a test, run it manually)
llama_build(test-chat-analysis.cpp)
llama_build_and_test(test-log.cpp  LABEL behavior)
llama_build_and_test(
    test-peg-parser.cpp
    peg-parser/simple-tokenize.cpp
    peg-parser/test-basic.cpp
    peg-parser/test-gbnf-generation.cpp
    peg-parser/test-json-parser.cpp
    peg-parser/test-python-dict-parser.cpp
    peg-parser/test-unicode.cpp
    peg-parser/tests.h
    LABEL behavior
)

if (NOT ${CMAKE_SYSTEM_PROCESSOR} MATCHES "s390x")
    set(MODEL_NAME "stories15M-q4_0.gguf")
    set(MODEL_HASH "SHA256=66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739")
else()
    set(MODEL_NAME "stories15M-be.Q4_0.gguf")
    set(MODEL_HASH "SHA256=9aec857937849d976f30397e97eb1cabb53eb9dcb1ce4611ba8247fb5f44c65d")
endif()
set(MODEL_DEST "${CMAKE_BINARY_DIR}/${MODEL_NAME}")

add_test(NAME test-download-model COMMAND ${CMAKE_COMMAND}
    -DREPO=ggml-org-dev/stories15M
    -DDEST=${MODEL_DEST}
    -DNAME=${MODEL_NAME}
    -DHASH=${MODEL_HASH}
    -P ${PROJECT_SOURCE_DIR}/cmake/download-models.cmake
)
set_tests_properties(test-download-model PROPERTIES FIXTURES_SETUP test-download-model)

# the context state cases against a real model, the sweep above uses the generated dummy ones
llama_test(test-llama-context  NAME test-llama-context-model  LABEL "model behavior backend"  ARGS -m "${MODEL_DEST}")
set_tests_properties(test-llama-context-model PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-thread-safety.cpp  LABEL "main backend"  ARGS -m "${MODEL_DEST}" -ngl 99 -p "The meaning of life is" -n 128 -c 256 -ub 32 -np 4 -t 2)
set_tests_properties(test-thread-safety PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-arg-parser.cpp  LABEL behavior)
llama_build_and_test(test-model-resolution.cpp  LABEL behavior)
# the test serves its repos from an httplib server, and the library links it privately
target_link_libraries(test-model-resolution PRIVATE cpp-httplib)

if (NOT LLAMA_SANITIZE_ADDRESS AND NOT GGML_SCHED_NO_REALLOC)
  # TODO: repair known memory leaks
  llama_build_and_test(test-opt.cpp  LABEL "main behavior backend"  LINK ggml)
endif()
if (GGML_METAL AND NOT GGML_BACKEND_DL)
    # calls the Metal backend's graph optimizer and fusion table directly
    llama_build_and_test(test-metal-graph-optimize.cpp  LABEL "main behavior backend"  LINK ggml ggml-metal)
    target_include_directories(test-metal-graph-optimize PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-metal)
endif()

llama_build(test-backend-ops.cpp LINK ggml Threads::Threads)

add_executable(test-cuda-fattn-launch-plan test-cuda-fattn-launch-plan.cpp)
target_include_directories(test-cuda-fattn-launch-plan PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
llama_test(test-cuda-fattn-launch-plan)

add_executable(test-cuda-fattn-resume-plan test-cuda-fattn-resume-plan.cpp)
target_include_directories(test-cuda-fattn-resume-plan PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
llama_test(test-cuda-fattn-resume-plan)

if (TARGET ggml-cpu AND NOT GGML_BACKEND_DL)
    add_executable(test-kv-stream-pages test-kv-stream-pages.cpp)
    target_include_directories(test-kv-stream-pages PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    target_link_libraries(test-kv-stream-pages PRIVATE ggml-base ggml-cpu)
    llama_test(test-kv-stream-pages)
endif()

add_executable(test-cuda-fattn-native test-cuda-fattn-native.cpp)
target_link_libraries(test-cuda-fattn-native PRIVATE ggml)
llama_test(test-cuda-fattn-native ARGS --backend CPU)
llama_test(test-cuda-fattn-native NAME test-cuda-fattn-native-gpu ARGS --backend CUDA0)
set_tests_properties(test-cuda-fattn-native-gpu PROPERTIES SKIP_RETURN_CODE 77)

add_executable(test-cuda-vmm-probe test-cuda-vmm-probe.cpp)
target_link_libraries(test-cuda-vmm-probe PRIVATE llama-common)
target_include_directories(test-cuda-vmm-probe PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
llama_test(test-cuda-vmm-probe)
llama_test_cmd(${CMAKE_COMMAND} NAME test-cuda-architecture-config
    ARGS -DPROJECT_SOURCE_DIR=${PROJECT_SOURCE_DIR} -P ${CMAKE_CURRENT_SOURCE_DIR}/test-cuda-architecture-config.cmake)
llama_test_cmd(${CMAKE_COMMAND} NAME test-cuda-kv-runtime-config
    ARGS -DPROJECT_SOURCE_DIR=${PROJECT_SOURCE_DIR} -P ${CMAKE_CURRENT_SOURCE_DIR}/test-cuda-kv-runtime-config.cmake)

add_executable(test-cuda-mmq-workspace test-cuda-mmq-workspace.cpp)
target_link_libraries(test-cuda-mmq-workspace PRIVATE ggml)
llama_test(test-cuda-mmq-workspace)

if (GGML_CUDA AND GGML_CUDA_FA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    if (TARGET test-memory-workspace)
        foreach(MODE IN ITEMS text scheduler native-text)
            add_test(NAME test-cuda-arena-${MODE} COMMAND ${CMAKE_COMMAND} -E env
                GGML_CUDA_TRACE_SCRATCH=1 $<TARGET_FILE:test-memory-workspace> --cuda-${MODE})
        endforeach()
    endif()
    if (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND TARGET test-memory-workspace)
        add_library(test-cuda-workspace-faults SHARED test-cuda-workspace-faults.cpp)
        target_link_libraries(test-cuda-workspace-faults PRIVATE CUDA::cublas ${CMAKE_DL_LIBS})
        add_test(NAME test-cuda-library-startup COMMAND ${CMAKE_COMMAND} -E env
            LD_PRELOAD=$<TARGET_FILE:test-cuda-workspace-faults> $<TARGET_FILE:test-memory-workspace> --cuda-library-startup)
        add_test(NAME test-cuda-workspace-failures COMMAND ${CMAKE_COMMAND} -E env
            LD_PRELOAD=$<TARGET_FILE:test-cuda-workspace-faults> $<TARGET_FILE:test-memory-workspace> --cuda-library-failures)
        add_test(NAME test-cuda-arena-idle-sync COMMAND ${CMAKE_COMMAND} -E env
            LD_PRELOAD=$<TARGET_FILE:test-cuda-workspace-faults> $<TARGET_FILE:test-memory-workspace> --cuda-idle-sync)
        add_test(NAME test-cuda-arena-recovery COMMAND ${CMAKE_COMMAND} -E env
            GGML_CUDA_TRACE_SCRATCH=1 LD_PRELOAD=$<TARGET_FILE:test-cuda-workspace-faults>
            $<TARGET_FILE:test-memory-workspace> --cuda-scheduler-failures)
        add_test(NAME test-cuda-vision-workspace-failures COMMAND ${CMAKE_COMMAND} -E env
            LD_PRELOAD=$<TARGET_FILE:test-cuda-workspace-faults> $<TARGET_FILE:test-mtmd-workspace> --cuda-operator-failures)
    endif()
    get_target_property(FATTN_TEST_ARCHITECTURES ggml-cuda CUDA_ARCHITECTURES)
    # skipped on Windows shared builds where the kv-stream test targets are not created
    if (TARGET test-kv-stream-vector-spans)
        foreach(TEST IN ITEMS vector-spans context tile tile-dispatch)
            target_sources(test-kv-stream-${TEST} PRIVATE kv-stream-pascal-native.cu)
            target_include_directories(test-kv-stream-${TEST} PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
            target_compile_definitions(test-kv-stream-${TEST} PRIVATE
                $<$<COMPILE_LANGUAGE:CUDA>:$<TARGET_PROPERTY:ggml-cuda,COMPILE_DEFINITIONS>>)
            if ("${TEST}" STREQUAL "vector-spans")
                target_compile_definitions(test-kv-stream-${TEST} PRIVATE KV_STREAM_PASCAL_CUDA_TEST)
            else()
                target_compile_definitions(test-kv-stream-${TEST} PRIVATE KV_STREAM_TILE_NATIVE_TEST)
            endif()
            set_property(TARGET test-kv-stream-${TEST} PROPERTY CUDA_ARCHITECTURES "${FATTN_TEST_ARCHITECTURES}")
            target_link_libraries(test-kv-stream-${TEST} PRIVATE ggml-cuda CUDA::cudart CUDA::cublas CUDA::cuda_driver)
        endforeach()
        target_sources(test-kv-stream-capture PRIVATE kv-stream-capture-native.cu)
        target_include_directories(test-kv-stream-capture PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
        target_compile_definitions(test-kv-stream-capture PRIVATE KV_CAPTURE_CUDA_TEST
            $<$<COMPILE_LANGUAGE:CUDA>:$<TARGET_PROPERTY:ggml-cuda,COMPILE_DEFINITIONS>>)
        set_property(TARGET test-kv-stream-capture PROPERTY CUDA_ARCHITECTURES "${FATTN_TEST_ARCHITECTURES}")
        target_link_libraries(test-kv-stream-capture PRIVATE CUDA::cudart CUDA::cublas CUDA::cuda_driver)
        target_link_libraries(test-kv-stream-copy PRIVATE ggml-cuda CUDA::cudart)
        target_compile_definitions(test-kv-stream-copy PRIVATE KV_COPY_CUDA_TEST)
    endif()
    add_executable(test-cuda-compiled-features test-cuda-compiled-features.cu)
    target_include_directories(test-cuda-compiled-features PRIVATE ${PROJECT_SOURCE_DIR}/ggml/include ${PROJECT_SOURCE_DIR}/ggml/src)
    target_compile_definitions(test-cuda-compiled-features PRIVATE $<TARGET_PROPERTY:ggml-cuda,COMPILE_DEFINITIONS>)
    target_compile_options(test-cuda-compiled-features PRIVATE $<TARGET_GENEX_EVAL:ggml-cuda,$<TARGET_PROPERTY:ggml-cuda,COMPILE_OPTIONS>>)
    set_target_properties(test-cuda-compiled-features PROPERTIES
        CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_ARCHITECTURES "${FATTN_TEST_ARCHITECTURES}")
    target_link_libraries(test-cuda-compiled-features PRIVATE ggml-base CUDA::cudart CUDA::cublas CUDA::cuda_driver)
    llama_test(test-cuda-compiled-features)
    set_tests_properties(test-cuda-compiled-features PROPERTIES SKIP_RETURN_CODE 77)
    foreach(TEST IN ITEMS device-buffer kv-host)
        llama_build(test-cuda-${TEST}.cpp)
        target_link_libraries(test-cuda-${TEST} PRIVATE CUDA::cudart)
    endforeach()
    add_test(NAME test-cuda-kv-host COMMAND ${CMAKE_COMMAND} -E env --unset=GGML_CUDA_NO_PINNED $<TARGET_FILE:test-cuda-kv-host>)
    add_test(NAME test-cuda-kv-host-disabled COMMAND ${CMAKE_COMMAND} -E env GGML_CUDA_NO_PINNED=1 $<TARGET_FILE:test-cuda-kv-host>)
    add_test(NAME test-cuda-device-buffer COMMAND ${CMAKE_COMMAND} -E env --unset=GGML_CUDA_ENABLE_UNIFIED_MEMORY $<TARGET_FILE:test-cuda-device-buffer>)
    add_test(NAME test-cuda-device-buffer-uvm COMMAND ${CMAKE_COMMAND} -E env GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 $<TARGET_FILE:test-cuda-device-buffer>)
    set_tests_properties(test-cuda-kv-host test-cuda-kv-host-disabled test-cuda-device-buffer test-cuda-device-buffer-uvm PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
    add_executable(test-cuda-fattn-spans test-cuda-fattn-spans.cu)
    target_include_directories(test-cuda-fattn-spans PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
    target_link_libraries(test-cuda-fattn-spans PRIVATE ggml CUDA::cudart)
    target_compile_options(test-cuda-fattn-spans PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-use_fast_math;-extended-lambda>)
    set_target_properties(test-cuda-fattn-spans PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_ARCHITECTURES "${FATTN_TEST_ARCHITECTURES}")
    llama_test(test-cuda-fattn-spans)
    set_tests_properties(test-cuda-fattn-spans PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(test-cuda-fattn-mma-resume test-cuda-fattn-spans.cu)
    target_compile_definitions(test-cuda-fattn-mma-resume PRIVATE FATTN_MMA_RESUME_ONLY)
    target_include_directories(test-cuda-fattn-mma-resume PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
    target_link_libraries(test-cuda-fattn-mma-resume PRIVATE ggml CUDA::cudart)
    target_compile_options(test-cuda-fattn-mma-resume PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-use_fast_math;-extended-lambda>)
    set_target_properties(test-cuda-fattn-mma-resume PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_ARCHITECTURES "${FATTN_TEST_ARCHITECTURES}")
    llama_test(test-cuda-fattn-mma-resume)
    set_tests_properties(test-cuda-fattn-mma-resume PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME test-cuda-fattn-prefill COMMAND test-cuda-fattn-mma-resume --prefill-only)
    set_tests_properties(test-cuda-fattn-prefill PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

    add_executable(test-cuda-fattn-decode-chunk test-cuda-fattn-decode-chunk.cu)
    target_include_directories(test-cuda-fattn-decode-chunk PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
    target_link_libraries(test-cuda-fattn-decode-chunk PRIVATE ggml CUDA::cudart)
    target_compile_options(test-cuda-fattn-decode-chunk PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-use_fast_math;-extended-lambda>)
    set_target_properties(test-cuda-fattn-decode-chunk PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_ARCHITECTURES "${FATTN_TEST_ARCHITECTURES}")
    llama_test(test-cuda-fattn-decode-chunk)
    set_tests_properties(test-cuda-fattn-decode-chunk PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(test-cuda-fattn-resume test-cuda-fattn-resume.cu)
    target_include_directories(test-cuda-fattn-resume PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
    target_link_libraries(test-cuda-fattn-resume PRIVATE ggml CUDA::cudart)
    target_compile_options(test-cuda-fattn-resume PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-use_fast_math;-extended-lambda>)
    set_target_properties(test-cuda-fattn-resume PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_ARCHITECTURES "${FATTN_TEST_ARCHITECTURES}")
    llama_test(test-cuda-fattn-resume)
    set_tests_properties(test-cuda-fattn-resume PROPERTIES SKIP_RETURN_CODE 77)
endif()

llama_build_and_test(test-backend-tensor.cpp LINK ggml)
llama_build_and_test(test-sleep.cpp LINK ggml)
llama_build_and_test(test-backend-sched.cpp LINK ggml)

if (BUILD_SHARED_LIBS)
    llama_build_and_test(test-llama-mmap.cpp ${PROJECT_SOURCE_DIR}/src/llama-impl.cpp ${PROJECT_SOURCE_DIR}/src/llama-mmap.cpp LABEL behavior)
    target_compile_definitions(test-llama-mmap PRIVATE LLAMA_BUILD)
else()
    llama_build_and_test(test-llama-mmap.cpp LABEL behavior)
endif()

llama_build_and_test(test-tiled-mulmat.cpp  LABEL "main behavior backend"  LINK ggml)
llama_build_and_test(test-model-load-cancel.cpp LABEL "model behavior")
llama_build_and_test(test-autorelease.cpp       LABEL "model behavior")
llama_build_and_test(test-backend-sampler.cpp   LABEL "model behavior backend")

if (APPLE)
    llama_build(test-rset-release.cpp)
    llama_build_and_test(test-host-buffer-release.cpp LINK ggml)
endif()

if (NOT GGML_BACKEND_DL AND GGML_CPU)
    # these tests use the backends directly and cannot be built with dynamic loading
    llama_build_and_test(test-barrier.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-fns.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-perf.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-rope.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-col2im-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-conv-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-gelu-quick.cpp  LABEL "main behavior backend"  LINK ggml)
endif()

# libmtmd
llama_build_and_test(test-mtmd-c-api.c  LABEL behavior  LINK mtmd)

foreach(TEST IN ITEMS workspace embeddings session projector-storage)
    llama_build_and_test(test-mtmd-${TEST}.cpp)
    target_link_libraries(test-mtmd-${TEST} PRIVATE mtmd)
    if (("${TEST}" STREQUAL "workspace" OR "${TEST}" STREQUAL "projector-storage") AND CMAKE_DL_LIBS)
        target_link_libraries(test-mtmd-${TEST} PRIVATE ${CMAKE_DL_LIBS})
    endif()
endforeach()

llama_build_and_test(test-mtmd-impl.cpp  LABEL behavior  LINK mtmd llama-common)

# GGUF model data fetcher library for tests that need real model metadata
# Only compile when cpp-httplib has SSL support (CPPHTTPLIB_OPENSSL_SUPPORT)
if (TARGET cpp-httplib)
    get_target_property(_cpp_httplib_defs cpp-httplib INTERFACE_COMPILE_DEFINITIONS)
    if (_cpp_httplib_defs MATCHES "CPPHTTPLIB_OPENSSL_SUPPORT")
        add_library(gguf-model-data STATIC gguf-model-data.cpp)
        target_link_libraries(gguf-model-data PRIVATE llama-common cpp-httplib)
        target_include_directories(gguf-model-data PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

        add_executable(test-gguf-model-data test-gguf-model-data.cpp)
        target_link_libraries(test-gguf-model-data PRIVATE gguf-model-data llama-common)
        llama_test(test-gguf-model-data  LABEL "model behavior")

        # test-quant-type-selection requires gguf-model-data for remote model metadata
        llama_build_and_test(test-quant-type-selection.cpp  LABEL "model behavior"  LINK llama)
        target_link_libraries(test-quant-type-selection PRIVATE gguf-model-data)
        target_compile_definitions(test-quant-type-selection PRIVATE
            SNAPSHOT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/snapshots")
    endif()
endif()

# dummy executable - not installed
get_filename_component(TEST_TARGET test-c.c NAME_WE)
add_executable(${TEST_TARGET} test-c.c)
target_link_libraries(${TEST_TARGET} PRIVATE llama)

if (NOT LLAMA_USE_SYSTEM_GGML)
    # Needs non-public ggml-impl.h
    llama_build_and_test(test-gguf.cpp  LABEL behavior  LINK ggml)

    # Needs non-public ggml{,-backend}-impl.h
    llama_build_and_test(test-alloc.cpp  LABEL "behavior backend"  LINK ggml)
    llama_build_and_test(test-backend-buffer.cpp)
    llama_build_and_test(test-backend-meta.cpp)
    llama_build_and_test(test-backend-execution.cpp)
endif()

llama_build(test-export-graph-ops.cpp)
if (TARGET gguf-model-data)
    target_link_libraries(test-export-graph-ops PRIVATE gguf-model-data)
    target_compile_definitions(test-export-graph-ops PRIVATE LLAMA_HF_FETCH)
endif()
