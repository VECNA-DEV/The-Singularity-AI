#include "singularity/kernels/elementwise.cuh"
#include "singularity/types.h"
#include <iostream>

namespace singularity {
namespace kernels {

#ifdef __CUDACC__
__global__ void elementwise_add_kernel(const float* A, const float* B, float* C, size_t N) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        C[idx] = A[idx] + B[idx];
    }
}

__global__ void elementwise_accumulate_kernel(float* A, const float* B, size_t N) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        A[idx] += B[idx];
    }
}

__global__ void elementwise_scale_kernel(float* A, float scale, size_t N) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        A[idx] *= scale;
    }
}
#endif

void elementwise_add(const Tensor& A, const Tensor& B, Tensor& C) {
    size_t N = A.numel();

    if (A.device() == Device::CUDA) {
#ifdef __CUDACC__
        int threads = 256;
        int blocks = (int)((N + threads - 1) / threads);
        elementwise_add_kernel<<<blocks, threads>>>(
            A.data_ptr<float>(),
            B.data_ptr<float>(),
            C.data_ptr<float>(),
            N
        );
        CUDA_CHECK(cudaGetLastError());
#endif
    } else {
        const float* a_ptr = A.data_ptr<float>();
        const float* b_ptr = B.data_ptr<float>();
        float* c_ptr = C.data_ptr<float>();
        #pragma omp parallel for
        for (size_t i = 0; i < N; ++i) {
            c_ptr[i] = a_ptr[i] + b_ptr[i];
        }
    }
}

void elementwise_accumulate(Tensor& A, const Tensor& B) {
    size_t N = A.numel();

    if (A.device() == Device::CUDA) {
#ifdef __CUDACC__
        int threads = 256;
        int blocks = (int)((N + threads - 1) / threads);
        elementwise_accumulate_kernel<<<blocks, threads>>>(
            A.data_ptr<float>(),
            B.data_ptr<float>(),
            N
        );
        CUDA_CHECK(cudaGetLastError());
#endif
    } else {
        float* a_ptr = A.data_ptr<float>();
        const float* b_ptr = B.data_ptr<float>();
        #pragma omp parallel for
        for (size_t i = 0; i < N; ++i) {
            a_ptr[i] += b_ptr[i];
        }
    }
}

void elementwise_scale(Tensor& A, float scale) {
    size_t N = A.numel();

    if (A.device() == Device::CUDA) {
#ifdef __CUDACC__
        int threads = 256;
        int blocks = (int)((N + threads - 1) / threads);
        elementwise_scale_kernel<<<blocks, threads>>>(
            A.data_ptr<float>(),
            scale,
            N
        );
        CUDA_CHECK(cudaGetLastError());
#endif
    } else {
        float* a_ptr = A.data_ptr<float>();
        #pragma omp parallel for
        for (size_t i = 0; i < N; ++i) {
            a_ptr[i] *= scale;
        }
    }
}

} // namespace kernels
} // namespace singularity
