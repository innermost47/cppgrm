# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Anthony Charretier

cmake_minimum_required(VERSION 3.22)
project(cppgrm LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(cppgrm INTERFACE)

target_include_directories(cppgrm INTERFACE 
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    $<INSTALL_INTERFACE:include>
)

add_library(grm::cppgrm ALIAS cppgrm)

option(CPPGRM_BUILD_TESTS "Build cppgrm's tests" OFF)
if(CPPGRM_BUILD_TESTS)
    enable_testing()
    add_executable(test_discover tests/test_discover.cpp)
    target_link_libraries(test_discover PRIVATE cppgrm)
    add_test(NAME discover_hidden_node COMMAND test_discover)
endif()