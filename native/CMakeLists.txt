# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.15)
project(FugueQuantNative VERSION 1.0.0 LANGUAGES CXX)

option(FQ_BUILD_EXAMPLE "Build a small C caller and register a smoke test" OFF)

add_library(fuguequant_native fuguequant.cpp fuguequant.h codebooks.inc)
add_library(FugueQuant::native ALIAS fuguequant_native)
target_include_directories(fuguequant_native PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>"
    "$<INSTALL_INTERFACE:include>")
set_target_properties(fuguequant_native PROPERTIES
    CXX_STANDARD 11 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES
    POSITION_INDEPENDENT_CODE ON VERSION 1.0.0 SOVERSION 1)
if(BUILD_SHARED_LIBS)
    target_compile_definitions(fuguequant_native PRIVATE FQ_BUILD_SHARED INTERFACE FQ_USE_SHARED)
endif()
if(MSVC)
    target_compile_options(fuguequant_native PRIVATE /fp:strict)
else()
    target_compile_options(fuguequant_native PRIVATE -fno-fast-math -ffp-contract=off)
endif()
install(TARGETS fuguequant_native
    RUNTIME DESTINATION bin LIBRARY DESTINATION lib ARCHIVE DESTINATION lib)
install(FILES fuguequant.h DESTINATION include)

if(FQ_BUILD_EXAMPLE)
    enable_language(C)
    add_executable(fq_example example.c)
    target_link_libraries(fq_example PRIVATE FugueQuant::native)
    set_target_properties(fq_example PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED YES)
    enable_testing()
    add_test(NAME fq_c_smoke COMMAND fq_example)
endif()
