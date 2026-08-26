#include "singularity/kernels/adamw.cuh"
#include <cmath>

namespace singularity {
namespace kernels {

#ifdef __CUDACC__
__global__ void adamw_step_kernel(
    float* __restrict__ params,
    const float* __restrict__ grads,
    float* __restrict__ exp_avg,
    float* __restrict__ exp_avg_sq,
    int64_t numel,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float bias_correction1,
    float bias_correction2
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numel) return;

    float p = params[idx];
    float g = grads[idx];
    float m = exp_avg[idx];
    float v = exp_avg_sq[idx];

    // Decoupled weight decay
    p = p - lr * weight_decay * p;

    // Update biased first and second moments
    m = beta1 * m + (1.0f - beta1) * g;
    v = beta2 * v + (1.0f - beta2) * g * g;

    exp_avg[idx] = m;
    exp_avg_sq[idx] = v;

    // Compute bias-corrected moments
    float m_hat = m / bias_correction1;
    float v_hat = v / bias_correction2;

    // Update parameters
    p = p - lr * (m_hat / (sqrtf(v_hat) + eps));
    params[idx] = p;
}
#endif

void adamw_step(
    Tensor& params,
    const Tensor& grads,
    Tensor& exp_avg,
    Tensor& exp_avg_sq,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    int step
) {
    int64_t numel = params.numel();
    float bias_correction1 = 1.0f - std::pow(beta1, (float)step);
    float bias_correction2 = 1.0f - std::pow(beta2, (float)step);

    if (params.device() == Device::CUDA) {
#ifdef __CUDACC__
        int threads = 256;
        int blocks = (int)((numel + threads - 1) / threads);

        adamw_step_kernel<<<blocks, threads>>>(
            params.data_ptr<float>(),
            grads.data_ptr<float>(),
            exp_avg.data_ptr<float>(),
            exp_avg_sq.data_ptr<float>(),
            numel,
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            bias_correction1,
            bias_correction2
        );
        CUDA_CHECK(cudaGetLastError());
#endif
    } else {
        float* p_ptr = params.data_ptr<float>();
        const float* g_ptr = grads.data_ptr<float>();
        float* m_ptr = exp_avg.data_ptr<float>();
        float* v_ptr = exp_avg_sq.data_ptr<float>();

        #pragma omp parallel for
        for (int64_t i = 0; i < numel; ++i) {
            float p = p_ptr[i];
            float g = g_ptr[i];
            float m = m_ptr[i];
            float v = v_ptr[i];

            p = p - lr * weight_decay * p;
            m = beta1 * m + (1.0f - beta1) * g;
            v = beta2 * v + (1.0f - beta2) * g * g;

            m_ptr[i] = m;
            v_ptr[i] = v;

            float m_hat = m / bias_correction1;
            float v_hat = v / bias_correction2;

            p_ptr[i] = p - lr * (m_hat / (std::sqrt(v_hat) + eps));
        }
    }
}

} // namespace kernels
} // namespace singularity
