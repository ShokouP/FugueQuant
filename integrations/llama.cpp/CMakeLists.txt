# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.18)
project(FugueQuantGGMLCheck LANGUAGES C CXX)

set(FQ_LLAMA_TREE "" CACHE PATH "Output directory of prepare.py")
option(GGML_PRIVATE_FQ "Allow the private FQ CPU types in this isolated build" OFF)
if(NOT GGML_PRIVATE_FQ OR NOT EXISTS "${FQ_LLAMA_TREE}/ggml/src/fq/fq-ggml.h")
    message(FATAL_ERROR "Prepare a source copy and pass -DGGML_PRIVATE_FQ=ON -DFQ_LLAMA_TREE=...")
endif()

# This example builds the isolated CPU backend only. No dependency downloads.
set(GIT_EXE OFF CACHE FILEPATH "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_CPU ON CACHE BOOL "" FORCE)
foreach(opt IN ITEMS METAL CUDA HIP VULKAN SYCL OPENCL BLAS ACCELERATE OPENMP
        BACKEND_DL NATIVE CPU_ALL_VARIANTS CPU_REPACK LLAMAFILE CCACHE
        BUILD_TESTS BUILD_EXAMPLES ALL_WARNINGS SSE42 AVX AVX2 FMA F16C BMI2)
    set(GGML_${opt} OFF CACHE BOOL "" FORCE)
endforeach()
add_subdirectory("${FQ_LLAMA_TREE}/ggml" ggml)
add_executable(fq_ggml_check check.cpp)
target_compile_features(fq_ggml_check PRIVATE cxx_std_17)
target_link_libraries(fq_ggml_check PRIVATE ggml ggml-cpu)
if(MSVC)
    target_compile_options(fq_ggml_check PRIVATE /fp:strict)
else()
    target_compile_options(fq_ggml_check PRIVATE -fno-fast-math -ffp-contract=off)
endif()
enable_testing()
add_test(NAME fq_ggml_check COMMAND fq_ggml_check)
