cmake_minimum_required(VERSION 3.20)

project(hellplusplus
    VERSION 0.1.0
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(hellc
    src/main.cpp
    src/lexer.cpp
    src/parser.cpp
    src/checker.cpp
    src/ir.cpp
)

if (MSVC)
    target_compile_options(hellc PRIVATE /W4)
else()
    target_compile_options(hellc PRIVATE -Wall -Wextra -Wpedantic)
endif()