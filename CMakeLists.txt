cmake_minimum_required(VERSION 3.20)
project(SingularityEngine LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Optimization flags
if(MSVC)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/O2 /W3 /openmp>)
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -Xcompiler="/O2 /W3 /openmp">)
else()
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -fopenmp>)
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -Xcompiler="-O3 -Wall -fopenmp">)
endif()

# CUDA architectures (Ampere, Ada Lovelace, Hopper)
set(CMAKE_CUDA_ARCHITECTURES 80 89 90)

# Include directories
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
)

# Find cuBLAS
find_package(CUDAToolkit REQUIRED)

# Source files for core engine
set(CORE_SOURCES
    src/memory/memory_pool.cu
    src/memory/tensor.cu
    src/kernels/gemm.cu
    src/kernels/rmsnorm.cu
    src/kernels/rope.cu
    src/kernels/swiglu.cu
    src/kernels/cross_entropy.cu
    src/kernels/flash_attention.cu
    src/kernels/adamw.cu
    src/kernels/elementwise.cu
    src/tokenizer/bpe.cpp
    src/data/dataloader.cpp
    src/nn/linear.cpp
    src/nn/attention.cpp
    src/nn/mlp.cpp
    src/nn/transformer_block.cpp
    src/nn/model.cu
    src/optim/adamw.cpp
    src/distributed/nccl_comm.cu
    src/distributed/ring_attention.cu
    src/inference/kv_cache.cu
    src/inference/sampler.cu
)

# Core engine static library
add_library(singularity_core STATIC ${CORE_SOURCES})
target_link_libraries(singularity_core PUBLIC CUDA::cublas CUDA::cudart)

find_library(NCCL_LIB nccl HINTS ${CUDA_TOOLKIT_ROOT_DIR}/lib64 /usr/local/cuda/lib64)
if(NCCL_LIB)
    target_link_libraries(singularity_core PUBLIC ${NCCL_LIB})
    target_compile_definitions(singularity_core PUBLIC USE_NCCL)
endif()

# Main executable CLI
add_executable(singularity src/main.cu)
target_link_libraries(singularity PRIVATE singularity_core)

# Test executables
add_executable(test_kernels tests/test_kernels.cu)
target_link_libraries(test_kernels PRIVATE singularity_core)

add_executable(test_autograd tests/test_autograd.cpp)
target_link_libraries(test_autograd PRIVATE singularity_core)

# Benchmark executables
add_executable(bench_attention benchmarks/bench_attention.cu)
target_link_libraries(bench_attention PRIVATE singularity_core)

add_executable(bench_throughput benchmarks/bench_throughput.cpp)
target_link_libraries(bench_throughput PRIVATE singularity_core)
