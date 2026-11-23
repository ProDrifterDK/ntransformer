# Out-of-tree build of the qwen4exp oracle dump tool against a built llama.cpp tree.
# Not part of the ntransformer root build.
#
#   cmake -S tools/qwen4exp_oracle -B /tmp/q4x-oracle-build -DLLAMA_DIR=/path/to/llama.cpp
#   cmake --build /tmp/q4x-oracle-build
cmake_minimum_required(VERSION 3.20)
project(qwen4exp_oracle CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(LLAMA_DIR "" CACHE PATH "llama.cpp source tree (with its build in LLAMA_BUILD_DIR)")
set(LLAMA_BUILD_DIR "${LLAMA_DIR}/build" CACHE PATH "llama.cpp build directory")
if(NOT EXISTS "${LLAMA_DIR}/include/llama.h")
    message(FATAL_ERROR "LLAMA_DIR=${LLAMA_DIR} has no include/llama.h")
endif()

set(LLAMA_LIB_DIR "${LLAMA_BUILD_DIR}/bin")
find_library(LLAMA_LIB llama PATHS "${LLAMA_LIB_DIR}" "${LLAMA_BUILD_DIR}/src" NO_DEFAULT_PATH REQUIRED)
find_library(GGML_LIB ggml PATHS "${LLAMA_LIB_DIR}" "${LLAMA_BUILD_DIR}/ggml/src" NO_DEFAULT_PATH REQUIRED)
find_library(GGML_BASE_LIB ggml-base PATHS "${LLAMA_LIB_DIR}" "${LLAMA_BUILD_DIR}/ggml/src" NO_DEFAULT_PATH REQUIRED)

execute_process(COMMAND git -C "${LLAMA_DIR}" rev-parse --short=9 HEAD
                OUTPUT_VARIABLE ORACLE_SHA OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
execute_process(COMMAND git -C "${LLAMA_DIR}" status --porcelain --untracked-files=no
                OUTPUT_VARIABLE ORACLE_DIRTY OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(ORACLE_DIRTY)
    set(ORACLE_SHA "${ORACLE_SHA}-dirty")
endif()
message(STATUS "oracle llama.cpp: ${LLAMA_DIR} @ ${ORACLE_SHA}")

add_executable(qwen4exp_dump dump.cpp)
target_include_directories(qwen4exp_dump PRIVATE "${LLAMA_DIR}/include" "${LLAMA_DIR}/ggml/include")
target_compile_definitions(qwen4exp_dump PRIVATE ORACLE_SHA="${ORACLE_SHA}")
target_link_libraries(qwen4exp_dump PRIVATE ${LLAMA_LIB} ${GGML_LIB} ${GGML_BASE_LIB})
get_filename_component(LLAMA_RPATH "${LLAMA_LIB}" DIRECTORY)
set_target_properties(qwen4exp_dump PROPERTIES BUILD_RPATH "${LLAMA_RPATH}")

# Golden hashes of the oracle's ggml-cpu quant dots for tests/test_quant_cpu.cpp (DESIGN-v2b 9, S2).
find_library(GGML_CPU_LIB ggml-cpu PATHS "${LLAMA_LIB_DIR}" "${LLAMA_BUILD_DIR}/ggml/src" NO_DEFAULT_PATH REQUIRED)
add_executable(qwen4exp_quant_golden quant_golden.cpp)
target_include_directories(qwen4exp_quant_golden PRIVATE "${LLAMA_DIR}/ggml/include")
target_compile_definitions(qwen4exp_quant_golden PRIVATE ORACLE_SHA="${ORACLE_SHA}")
target_link_libraries(qwen4exp_quant_golden PRIVATE ${GGML_CPU_LIB} ${GGML_LIB} ${GGML_BASE_LIB})
set_target_properties(qwen4exp_quant_golden PROPERTIES BUILD_RPATH "${LLAMA_RPATH}")
