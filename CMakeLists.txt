cmake_minimum_required(VERSION 3.16)
project(CS200_Cpp_DL LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Include directories
include_directories(include)

# Find all source files recursively
file(GLOB_RECURSE SRC_FILES "src/*.cpp")

# Create the executable
add_executable(nn_demo ${SRC_FILES})
