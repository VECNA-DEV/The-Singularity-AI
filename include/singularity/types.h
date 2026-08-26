#pragma once

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <cstdint>
#include <cmath>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#define HD_INLINE __host__ __device__ inline
#define D_INLINE __device__ inline
#define H_INLINE __host__ inline
#else
#define HD_INLINE inline
#define D_INLINE inline
#define H_INLINE inline
#endif

namespace singularity {

enum class DType {
    FLOAT32,
    FLOAT16,
    BFLOAT16,
    INT32,
    INT64
};

inline size_t dtype_size(DType dtype) {
    switch (dtype) {
        case DType::FLOAT32: return sizeof(float);
        case DType::FLOAT16: return 2;
        case DType::BFLOAT16: return 2;
        case DType::INT32: return sizeof(int32_t);
        case DType::INT64: return sizeof(int64_t);
        default: return sizeof(float);
    }
}

inline std::string dtype_to_string(DType dtype) {
    switch (dtype) {
        case DType::FLOAT32: return "float32";
        case DType::FLOAT16: return "float16";
        case DType::BFLOAT16: return "bfloat16";
        case DType::INT32: return "int32";
        case DType::INT64: return "int64";
        default: return "unknown";
    }
}

enum class Device {
    CPU,
    CUDA
};

#ifdef __CUDACC__
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err = call;                                               \
        if (err != cudaSuccess) {                                             \
            std::cerr << "CUDA Error at " << __FILE__ << ":" << __LINE__     \
                      << " code=" << err << " (" << cudaGetErrorString(err)  \
                      << ") \"" #call "\"" << std::endl;                     \
            throw std::runtime_error("CUDA call failed: " #call);             \
        }                                                                     \
    } while (0)

#define CUBLAS_CHECK(call)                                                    \
    do {                                                                      \
        cublasStatus_t status = call;                                         \
        if (status != CUBLAS_STATUS_SUCCESS) {                                \
            std::cerr << "cuBLAS Error at " << __FILE__ << ":" << __LINE__   \
                      << " code=" << status << " \"" #call "\"" << std::endl;\
            throw std::runtime_error("cuBLAS call failed: " #call);           \
        }                                                                     \
    } while (0)
#else
#define CUDA_CHECK(call) (void)(call)
#define CUBLAS_CHECK(call) (void)(call)
#endif

// Numerical constants
constexpr float EPSILON = 1e-5f;
constexpr float PI = 3.14159265358979323846f;

} // namespace singularity
