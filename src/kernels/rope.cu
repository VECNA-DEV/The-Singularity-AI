#include "singularity/kernels/rope.cuh"
#include <cmath>

namespace singularity {
namespace kernels {

#ifdef __CUDACC__
__global__ void rope_forward_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int B, int S, int H, int D,
    int start_pos,
    float theta_base
) {
    // Thread mapping: each thread handles a 2D pair (dim_idx and dim_idx + 1)
    int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half_d = D / 2;
    int total_pairs = B * S * H * half_d;

    if (pair_idx >= total_pairs) return;

    int d_pair = pair_idx % half_d;
    int tmp = pair_idx / half_d;
    int h = tmp % H;
    tmp = tmp / H;
    int s = tmp % S;
    int b = tmp / S;

    int pos = start_pos + s;

    // Calculate frequency theta_i = theta_base^(-2 * d_pair / D)
    float freq = 1.0f / powf(theta_base, (2.0f * (float)d_pair) / (float)D);
    float angle = (float)pos * freq;
    float cos_val = cosf(angle);
    float sin_val = sinf(angle);

    int idx0 = ((b * S + s) * H + h) * D + (2 * d_pair);
    int idx1 = idx0 + 1;

    float x0 = input[idx0];
    float x1 = input[idx1];

    output[idx0] = x0 * cos_val - x1 * sin_val;
    output[idx1] = x0 * sin_val + x1 * cos_val;
}

__global__ void rope_backward_kernel(
    const float* __restrict__ dY,
    float* __restrict__ dX,
    int B, int S, int H, int D,
    int start_pos,
    float theta_base
) {
    int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half_d = D / 2;
    int total_pairs = B * S * H * half_d;

    if (pair_idx >= total_pairs) return;

    int d_pair = pair_idx % half_d;
    int tmp = pair_idx / half_d;
    int h = tmp % H;
    tmp = tmp / H;
    int s = tmp % S;
    int b = tmp / S;

    int pos = start_pos + s;

    float freq = 1.0f / powf(theta_base, (2.0f * (float)d_pair) / (float)D);
    float angle = (float)pos * freq;
    float cos_val = cosf(angle);
    float sin_val = sinf(angle);

    int idx0 = ((b * S + s) * H + h) * D + (2 * d_pair);
    int idx1 = idx0 + 1;

    float dy0 = dY[idx0];
    float dy1 = dY[idx1];

    // Inverse rotation (angle = -angle)
    dX[idx0] = dy0 * cos_val + dy1 * sin_val;
    dX[idx1] = -dy0 * sin_val + dy1 * cos_val;
}
#endif

void rope_forward(
    const Tensor& input,
    Tensor& output,
    int start_pos,
    float theta_base
) {
    int64_t B = input.size(0);
    int64_t S = input.size(1);
    int64_t H = input.size(2);
    int64_t D = input.size(3);

    if (input.device() == Device::CUDA) {
#ifdef __CUDACC__
        int total_pairs = (int)(B * S * H * (D / 2));
        int threads = 256;
        int blocks = (total_pairs + threads - 1) / threads;

        rope_forward_kernel<<<blocks, threads>>>(
            input.data_ptr<float>(),
            output.data_ptr<float>(),
            (int)B, (int)S, (int)H, (int)D,
            start_pos,
            theta_base
        );
        CUDA_CHECK(cudaGetLastError());
#endif
    } else {
        const float* in_ptr = input.data_ptr<float>();
        float* out_ptr = output.data_ptr<float>();

        #pragma omp parallel for collapse(3)
        for (int64_t b = 0; b < B; ++b) {
            for (int64_t s = 0; s < S; ++s) {
                for (int64_t h = 0; h < H; ++h) {
                    int pos = start_pos + (int)s;
                    for (int64_t d_pair = 0; d_pair < D / 2; ++d_pair) {
                        float freq = 1.0f / std::pow(theta_base, (2.0f * (float)d_pair) / (float)D);
                        float angle = (float)pos * freq;
                        float cos_val = std::cos(angle);
                        float sin_val = std::sin(angle);

                        int64_t idx0 = ((b * S + s) * H + h) * D + (2 * d_pair);
                        int64_t idx1 = idx0 + 1;

                        float x0 = in_ptr[idx0];
                        float x1 = in_ptr[idx1];

                        out_ptr[idx0] = x0 * cos_val - x1 * sin_val;
                        out_ptr[idx1] = x0 * sin_val + x1 * cos_val;
                    }
                }
            }
        }
    }
}

void rope_backward(
    const Tensor& dY,
    Tensor& dX,
    int start_pos,
    float theta_base
) {
    int64_t B = dY.size(0);
    int64_t S = dY.size(1);
    int64_t H = dY.size(2);
    int64_t D = dY.size(3);

    if (dY.device() == Device::CUDA) {
#ifdef __CUDACC__
        int total_pairs = (int)(B * S * H * (D / 2));
        int threads = 256;
        int blocks = (total_pairs + threads - 1) / threads;

        rope_backward_kernel<<<blocks, threads>>>(
            dY.data_ptr<float>(),
            dX.data_ptr<float>(),
            (int)B, (int)S, (int)H, (int)D,
            start_pos,
            theta_base
        );
        CUDA_CHECK(cudaGetLastError());
#endif
    } else {
        const float* dy_ptr = dY.data_ptr<float>();
        float* dx_ptr = dX.data_ptr<float>();

        #pragma omp parallel for collapse(3)
        for (int64_t b = 0; b < B; ++b) {
            for (int64_t s = 0; s < S; ++s) {
                for (int64_t h = 0; h < H; ++h) {
                    int pos = start_pos + (int)s;
                    for (int64_t d_pair = 0; d_pair < D / 2; ++d_pair) {
                        float freq = 1.0f / std::pow(theta_base, (2.0f * (float)d_pair) / (float)D);
                        float angle = (float)pos * freq;
                        float cos_val = std::cos(angle);
                        float sin_val = std::sin(angle);

                        int64_t idx0 = ((b * S + s) * H + h) * D + (2 * d_pair);
                        int64_t idx1 = idx0 + 1;

                        float dy0 = dy_ptr[idx0];
                        float dy1 = dy_ptr[idx1];

                        dx_ptr[idx0] = dy0 * cos_val + dy1 * sin_val;
                        dx_ptr[idx1] = -dy0 * sin_val + dy1 * cos_val;
                    }
                }
            }
        }
    }
}

} // namespace kernels
} // namespace singularity
