cmake_minimum_required(VERSION 3.20)

project(
    MLNetworkIntrusionDetection
    VERSION 1.0.0
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(
        CMAKE_BUILD_TYPE Release
        CACHE STRING "Build type" FORCE
    )
endif()

if(MSVC)
    add_compile_options(/W4 /EHsc /fp:precise)
else()
    add_compile_options(-Wall -Wextra -Wpedantic)
endif()

add_library(
    ml_ids_core STATIC

    cpp/src/matrix.cpp
    cpp/src/dataset.cpp
    cpp/src/shared_orders.cpp
    cpp/src/logistic_regression.cpp
    cpp/src/saved_model.cpp
)

target_include_directories(
    ml_ids_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp/include
)

function(add_ml_program name source)
    add_executable(${name} ${source})

    target_link_libraries(
        ${name} PRIVATE ml_ids_core
    )
endfunction()

add_ml_program(
    train_sample
    cpp/src/train_sample.cpp
)

add_ml_program(
    train_full
    cpp/src/train_full.cpp
)

if(WIN32)
    add_ml_program(
        benchmark_memory
        cpp/src/benchmark_memory.cpp
    )

    add_ml_program(
        benchmark_shared
        cpp/src/benchmark_shared.cpp
    )

    target_link_libraries(
        benchmark_memory PRIVATE Psapi
    )

    target_link_libraries(
        benchmark_shared PRIVATE Psapi
    )
endif()

include(CTest)

if(BUILD_TESTING)

    set(UNIT_TESTS
        test_math
        test_gradient
        test_training
        test_minibatch
        test_reproducibility
        test_partial_batch
        test_adaptive
        test_restore
        test_invalid_inputs
        test_matrix
        test_matrix_training
        test_invalid_model
        test_invalid_orders
        test_invalid_dataset
    )

    foreach(test_name IN LISTS UNIT_TESTS)

        add_ml_program(
            ${test_name}
            cpp/tests/${test_name}.cpp
        )

        add_test(
            NAME ${test_name}
            COMMAND $<TARGET_FILE:${test_name}>
        )

        set_tests_properties(
            ${test_name}
            PROPERTIES
            LABELS "unit"
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        )

    endforeach()

    set(INTEGRATION_TESTS
        test_dataset
        test_dataset_roundtrip
        test_shared_orders
        test_saved_model
    )

    foreach(test_name IN LISTS INTEGRATION_TESTS)

        add_ml_program(
            ${test_name}
            cpp/tests/${test_name}.cpp
        )

        add_test(
            NAME ${test_name}
            COMMAND $<TARGET_FILE:${test_name}>
        )

        set_tests_properties(
            ${test_name}
            PROPERTIES
            LABELS "integration"
            WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/build
        )

    endforeach()

endif()