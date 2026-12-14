cmake_minimum_required(VERSION 3.20)
project(FlexKVCache VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(FLEX_KV_ENABLE_ASAN "Enable AddressSanitizer" ON)
option(FLEX_KV_BUILD_TESTS "Build unit tests" ON)
option(FLEX_KV_BUILD_BENCHMARKS "Build performance benchmarks" ON)

# ==============================================================================
# Common compiler options (must be placed BEFORE add_library / add_executable)
# ==============================================================================
if(MSVC)
    add_compile_options(/utf-8 /W4)
    if(FLEX_KV_ENABLE_ASAN)
        # MSVC /fsanitize=address is incompatible with /RTC1 (default in Debug) and /INCREMENTAL
        string(REPLACE "/RTC1" "" CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG}")
        string(REPLACE "/RTCsu" "" CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG}")
        add_compile_options(/fsanitize=address)
        add_link_options(/INCREMENTAL:NO)
    endif()
else()
    add_compile_options(-Wall -Wextra -Wpedantic)
    if(FLEX_KV_ENABLE_ASAN)
        add_compile_options(-fsanitize=address -fno-omit-frame-pointer)
        add_link_options(-fsanitize=address)
    endif()
endif()

# ==============================================================================
# Core Library Target
# ==============================================================================
add_library(flex_kv STATIC
    src/block_pool.cpp
    src/block_guard.cpp
    src/sharded_lru_cache.cpp
    src/prefix_kv_cache.cpp
    src/bloom_filter.cpp
    src/disk_tier.cpp
)
target_include_directories(flex_kv PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

# ==============================================================================
# Unit Tests (GoogleTest)
# ==============================================================================
if(FLEX_KV_BUILD_TESTS)
    enable_testing()

    find_package(GTest CONFIG QUIET)
    if(NOT GTest_FOUND)
        include(FetchContent)
        set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
        set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
        set(FETCHCONTENT_UPDATES_DISCONNECTED ON CACHE BOOL "" FORCE)
        FetchContent_Declare(
            googletest
            GIT_REPOSITORY https://github.com/google/googletest.git
            GIT_TAG v1.15.2
            GIT_SHALLOW TRUE
        )
        FetchContent_MakeAvailable(googletest)
    endif()

    include(GoogleTest)

    function(flex_kv_add_test target_name)
        add_executable(${target_name} ${ARGN})
        target_link_libraries(${target_name} PRIVATE flex_kv GTest::gtest_main)
        if(MSVC AND FLEX_KV_ENABLE_ASAN)
            get_filename_component(_msvc_bin_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
            add_custom_command(TARGET ${target_name} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${_msvc_bin_dir}/clang_rt.asan_dynamic-x86_64.dll"
                    "$<TARGET_FILE_DIR:${target_name}>"
                COMMENT "Copying MSVC ASan runtime DLL for ${target_name}"
            )
        endif()
        gtest_discover_tests(${target_name} DISCOVERY_MODE PRE_TEST)
    endfunction()

    flex_kv_add_test(smoke_test tests/smoke_test.cpp)
    flex_kv_add_test(block_pool_test tests/block_pool_test.cpp)
    flex_kv_add_test(block_guard_test tests/block_guard_test.cpp)
    flex_kv_add_test(sharded_lru_cache_test tests/sharded_lru_cache_test.cpp)
    flex_kv_add_test(prefix_kv_cache_test tests/prefix_kv_cache_test.cpp)
    flex_kv_add_test(bloom_filter_test tests/bloom_filter_test.cpp)
    flex_kv_add_test(disk_tier_test tests/disk_tier_test.cpp)
    set_property(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} PROPERTY VS_STARTUP_PROJECT disk_tier_test)
endif()

# ==============================================================================
# Performance Benchmarks (Zero-dependency C++17 micro & scenario benchmarks)
# ==============================================================================
if(FLEX_KV_BUILD_BENCHMARKS)
    add_executable(kv_cache_bench bench/kv_cache_bench.cpp)
    target_link_libraries(kv_cache_bench PRIVATE flex_kv)
endif()
