#include "singularity/kernels/swiglu.cuh"
#include <cmath>

namespace singularity {
namespace kernels {

#ifdef __CUDACC__
__device__ inline float silu_device(float x) {
    return x / (1.0f + expf(-x));
}

__device__ inline float d_silu_device(float x) {
    float sig = 1.0f / (1.0f + expf(-x));
    return sig * (1.0f + x * (1.0f - sig));
}

__global__ void swiglu_forward_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int64_t numel
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numel) return;

    float g = gate[idx];
    float u = up[idx];
    out[idx] = silu_device(g) * u;
}

__global__ void swiglu_backward_kernel(
    const float* __restrict__ dOut,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ dGate,
    float* __restrict__ dUp,
    int64_t numel
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numel) return;

    float dout = dOut[idx];
    float g = gate[idx];
    float u = up[idx];

    dUp[idx] = dout * silu_device(g);
    dGate[idx] = dout * u * d_silu_device(g);
}
#endif

inline float silu_cpu(float x) {
    return x / (1.0f + std::exp(-x));
}

inline float d_silu_cpu(float x) {
    float sig = 1.0f / (1.0f + std::exp(-x));
    return sig * (1.0f + x * (1.0f - sig));
}

void swiglu_forward(
    const Tensor& gate,
    const Tensor& up,
    Tensor& out
) {
    int64_t numel = gate.numel();

    if (gate.device() == Device::CUDA) {
#ifdef __CUDACC__
        int threads = 256;
        int blocks = (int)((numel + threads - 1) / threads);

        swiglu_forward_kernel<<<blocks, threads>>>(
            gate.data_ptr<float>(),
            up.data_ptr<float>(),
            out.data_ptr<float>(),
            numel
        );
        CUDA_CHECK(cudaGetLastError());
#endif
    } else {
        const float* g_ptr = gate.data_ptr<float>();
        const float* u_ptr = up.data_ptr<float>();
        float* o_ptr = out.data_ptr<float>();

        #pragma omp parallel for
        for (int64_t i = 0; i < numel; ++i) {
            o_ptr[i] = silu_cpu(g_ptr[i]) * u_ptr[i];
        }
    }
}

void swiglu_backward(
    const Tensor& dOut,
    const Tensor& gate,
    const Tensor& up,
    Tensor& dGate,
    Tensor& dUp
) {
    int64_t numel = dOut.numel();

    if (dOut.device() == Device::CUDA) {
#ifdef __CUDACC__
        int threads = 256;
        int blocks = (int)((numel + threads - 1) / threads);

        swiglu_backward_kernel<<<blocks, threads>>>(
            dOut.data_ptr<float>(),
            gate.data_ptr<float>(),
            up.data_ptr<float>(),
            dGate.data_ptr<float>(),
            dUp.data_ptr<float>(),
            numel
        );
        CUDA_CHECK(cudaGetLastError());
#endif
    } else {
        const float* dout_ptr = dOut.data_ptr<float>();
        const float* g_ptr = gate.data_ptr<float>();
        const float* u_ptr = up.data_ptr<float>();
        float* dg_ptr = dGate.data_ptr<float>();
        float* du_ptr = dUp.data_ptr<float>();

        #pragma omp parallel for
        for (int64_t i = 0; i < numel; ++i) {
            float dout = dout_ptr[i];
            float g = g_ptr[i];
            float u = u_ptr[i];
            du_ptr[i] = dout * silu_cpu(g);
            dg_ptr[i] = dout * u * d_silu_cpu(g);
        }
    }
}

} // namespace kernels
} // namespace singularity
