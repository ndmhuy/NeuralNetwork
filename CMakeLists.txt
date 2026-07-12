cmake_minimum_required(VERSION 3.16)
project(CS200_Cpp_DL LANGUAGES CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Include directories
include_directories(include)

# Find all source files recursively
file(GLOB_RECURSE SRC_FILES "src/*.cpp" "src/*.mm")
file(GLOB_RECURSE METAL_FILES "src/*.metal")

# Create a list of library source files (excluding main.cpp and benchmark.cpp)
set(LIB_SRC_FILES ${SRC_FILES})
list(REMOVE_ITEM LIB_SRC_FILES "${CMAKE_CURRENT_SOURCE_DIR}/src/main.cpp")
list(REMOVE_ITEM LIB_SRC_FILES "${CMAKE_CURRENT_SOURCE_DIR}/src/benchmark.cpp")
list(REMOVE_ITEM LIB_SRC_FILES "${CMAKE_CURRENT_SOURCE_DIR}/src/quant.cpp")
list(REMOVE_ITEM LIB_SRC_FILES "${CMAKE_CURRENT_SOURCE_DIR}/src/protein.cpp")
list(REMOVE_ITEM LIB_SRC_FILES "${CMAKE_CURRENT_SOURCE_DIR}/src/gaussian_rl.cpp")
list(REMOVE_ITEM LIB_SRC_FILES "${CMAKE_CURRENT_SOURCE_DIR}/src/poker_rl.cpp")
list(REMOVE_ITEM LIB_SRC_FILES "${CMAKE_CURRENT_SOURCE_DIR}/src/vae.cpp")
list(REMOVE_ITEM LIB_SRC_FILES "${CMAKE_CURRENT_SOURCE_DIR}/src/cpu_vs_gpu_bench.cpp")
list(REMOVE_ITEM LIB_SRC_FILES "${CMAKE_CURRENT_SOURCE_DIR}/src/generate_digits.cpp")

# Create the main executable
add_executable(nn_demo ${LIB_SRC_FILES} src/main.cpp)

# Enable Objective-C++
set_source_files_properties(${SRC_FILES} PROPERTIES LANGUAGE CXX)
foreach(file ${SRC_FILES})
    if(file MATCHES "\\.mm$")
        set_source_files_properties(${file} PROPERTIES LANGUAGE OBJCXX)
        set_source_files_properties(${file} PROPERTIES COMPILE_FLAGS "-fobjc-arc")
    endif()
endforeach()

# Metal frameworks
find_library(METAL_LIBRARY Metal)
find_library(FOUNDATION_LIBRARY Foundation)
find_library(QUARTZCORE_LIBRARY QuartzCore)
target_link_libraries(nn_demo ${METAL_LIBRARY} ${FOUNDATION_LIBRARY} ${QUARTZCORE_LIBRARY})

# Compile Metal shaders (Disabled for CPU-only build)
# add_custom_command(
#     TARGET nn_demo POST_BUILD
#     COMMAND xcrun -sdk macosx metal -c ${METAL_FILES}
#     COMMAND xcrun -sdk macosx metallib *.air -o default.metallib
#     COMMAND rm *.air
#     WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
#     COMMENT "Compiling Metal shaders"
# )

# Create the test runner executable
file(GLOB_RECURSE TEST_FILES "tests/*.cpp")
if(TEST_FILES)
    add_executable(test_runner ${LIB_SRC_FILES} ${TEST_FILES})
    target_link_libraries(test_runner ${METAL_LIBRARY} ${FOUNDATION_LIBRARY} ${QUARTZCORE_LIBRARY})
endif()

# Create the benchmark executable
add_executable(nn_benchmark ${LIB_SRC_FILES} src/benchmark.cpp)
target_link_libraries(nn_benchmark ${METAL_LIBRARY} ${FOUNDATION_LIBRARY} ${QUARTZCORE_LIBRARY})

# Create the quant demo executable
add_executable(quant_demo ${LIB_SRC_FILES} src/quant.cpp)
target_link_libraries(quant_demo ${METAL_LIBRARY} ${FOUNDATION_LIBRARY} ${QUARTZCORE_LIBRARY})

# Create the protein demo executable
add_executable(protein_demo ${LIB_SRC_FILES} src/protein.cpp)
target_link_libraries(protein_demo ${METAL_LIBRARY} ${FOUNDATION_LIBRARY} ${QUARTZCORE_LIBRARY})

# Create the gaussian rl demo executable
add_executable(gaussian_rl_demo ${LIB_SRC_FILES} src/gaussian_rl.cpp)
target_link_libraries(gaussian_rl_demo ${METAL_LIBRARY} ${FOUNDATION_LIBRARY} ${QUARTZCORE_LIBRARY})

# Create the poker rl demo executable
add_executable(poker_rl_demo ${LIB_SRC_FILES} src/poker_rl.cpp)
target_link_libraries(poker_rl_demo ${METAL_LIBRARY} ${FOUNDATION_LIBRARY} ${QUARTZCORE_LIBRARY})

# Create the VAE demo executable
add_executable(vae_demo ${LIB_SRC_FILES} src/vae.cpp)
target_link_libraries(vae_demo ${METAL_LIBRARY} ${FOUNDATION_LIBRARY} ${QUARTZCORE_LIBRARY})

# Create the CPU vs GPU benchmark executable
add_executable(nn_cpu_vs_gpu_bench ${LIB_SRC_FILES} src/cpu_vs_gpu_bench.cpp)
target_link_libraries(nn_cpu_vs_gpu_bench ${METAL_LIBRARY} ${FOUNDATION_LIBRARY} ${QUARTZCORE_LIBRARY})

# Create the VAE guided digit generator demo
add_executable(generate_digits_demo ${LIB_SRC_FILES} src/generate_digits.cpp)
target_link_libraries(generate_digits_demo ${METAL_LIBRARY} ${FOUNDATION_LIBRARY} ${QUARTZCORE_LIBRARY})




