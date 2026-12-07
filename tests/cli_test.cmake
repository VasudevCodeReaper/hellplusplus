cmake_minimum_required(VERSION 3.20)

set(arguments "${SOURCE}")
get_filename_component(source_directory "${SOURCE}" DIRECTORY)
if (CASE STREQUAL "xor_ir")
    list(PREPEND arguments --ir)
elseif (CASE STREQUAL "xor_training" OR CASE STREQUAL "run_unbound")
    get_filename_component(source_name "${SOURCE}" NAME)
    set(arguments run "${source_name}")
endif()

execute_process(
    COMMAND "${HELLC}" ${arguments}
    WORKING_DIRECTORY "${source_directory}"
    RESULT_VARIABLE status
    OUTPUT_VARIABLE output
    ERROR_VARIABLE error
    TIMEOUT 15
)

function(require_text actual expected)
    string(FIND "${actual}" "${expected}" position)
    if (position EQUAL -1)
        message(FATAL_ERROR "Expected '${expected}' in:\n${actual}")
    endif()
endfunction()

if (CASE STREQUAL "run_unbound")
    if (NOT "${status}" STREQUAL "1")
        message(FATAL_ERROR "Expected run to try reading the uninitialized input.\n${output}${error}")
    endif()
    require_text("${error}" "tensor 'x' has no values")
    return()
endif()

if (CASE STREQUAL "bad_matmul" OR CASE STREQUAL "bad_token")
    if (NOT "${status}" STREQUAL "1")
        message(FATAL_ERROR "Expected a compiler error, got '${status}'.\n${output}${error}")
    endif()
    if (CASE STREQUAL "bad_matmul")
        require_text("${error}" "inner dimensions 3 and 5 differ at line 4, column 11")
    else()
        require_text("${error}" "unexpected character '$' at line 1, column 18")
    endif()
    return()
endif()

if (NOT "${status}" STREQUAL "0")
    message(FATAL_ERROR "hellc failed with '${status}'.\n${output}${error}")
endif()

string(REPLACE "\r" "" output "${output}")
if (CASE STREQUAL "legacy_ir")
    require_text("${output}" "%0 = matmul @x, @w : tensor<f32>[2, 1]")
elseif (CASE STREQUAL "cpu_matmul")
    require_text("${output}" "y [2, 1]\n  [17.000000]\n  [39.000000]")
elseif (CASE STREQUAL "xor_ir")
    require_text("${output}" "%1 = add %0, @b1 : tensor<f32>[4, 4]")
    require_text("${output}" "%5 = mse %4, @target : tensor<f32>[1, 1]")
elseif (CASE STREQUAL "xor_training")
    string(REGEX MATCH "Initial loss: ([0-9.]+)" initial_line "${output}")
    set(initial_loss "${CMAKE_MATCH_1}")
    string(REGEX MATCH "Epoch 2000/2000  loss: ([0-9.]+)" final_line "${output}")
    set(final_loss "${CMAKE_MATCH_1}")
    if (NOT initial_line OR NOT final_line OR
        initial_loss LESS 0.1 OR final_loss GREATER 0.001)
        message(FATAL_ERROR "XOR loss did not fall below 0.001.\n${output}")
    endif()

    set(row "  \\[([-0-9.]+)\\]")
    string(REGEX MATCH "prediction \\[4, 1\\]\n${row}\n${row}\n${row}\n${row}" predictions "${output}")
    if (NOT predictions OR CMAKE_MATCH_1 GREATER_EQUAL 0.5 OR
        CMAKE_MATCH_2 LESS 0.5 OR CMAKE_MATCH_3 LESS 0.5 OR CMAKE_MATCH_4 GREATER_EQUAL 0.5)
        message(FATAL_ERROR "XOR predictions should classify as [0, 1, 1, 0].\n${output}")
    endif()
endif()
