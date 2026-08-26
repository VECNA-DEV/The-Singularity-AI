#include "singularity/kernels/rmsnorm.cuh"
#include <cmath>
#include <iostream>

namespace singularity {
namespace kernels {

#ifdef __CUDACC__
// Warp-level reduction using registers (__shfl_down_sync)
__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

// Block-level reduction combining warp shuffles
__device__ __forceinline__ float block_reduce_sum(float val) {
    static __shared__ float shared[32];
    int lane = threadIdx.x % 32;
    int wid = threadIdx.x / 32;

    val = warp_reduce_sum(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < blockDim.x / 32) ? shared[lane] : 0.0f;
    if (wid == 0) {
        val = warp_reduce_sum(val);
    }
    return val;
}

// ==============================================================================
// 1. RMSNORM CUDA FORWARD KERNEL
// ==============================================================================
__global__ void rmsnorm_forward_kernel(
    const float* __restrict__ X,
    const float* __restrict__ gamma,
    float* __restrict__ Y,
    float* __restrict__ rstd,
    int num_rows,
    int hidden_dim,
    float eps
) {
    int row = blockIdx.x;
    if (row >= num_rows) return;

    const float* row_x = X + row * hidden_dim;
    float* row_y = Y + row * hidden_dim;

    // 1. Compute sum of squares in shared memory / registers
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        float val = row_x[i];
        sum_sq += val * val;
    }
    sum_sq = block_reduce_sum(sum_sq);

    __shared__ float s_rstd;
    if (threadIdx.x == 0) {
        s_rstd = rsqrtf((sum_sq / (float)hidden_dim) + eps);
        rstd[row] = s_rstd;
    }
    __syncthreads();

    // 2. Normalize and scale by gamma
    float r = s_rstd;
    for (int i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        row_y[i] = row_x[i] * r * gamma[i];
    }
}

// ==============================================================================
// 2. RMSNORM CUDA BACKWARD dX KERNEL (Row-wise parallel)
// ==============================================================================
__global__ void rmsnorm_dx_backward_kernel(
    const float* __restrict__ dY,
    const float* __restrict__ X,
    const float* __restrict__ gamma,
    const float* __restrict__ rstd,
    float* __restrict__ dX,
    int num_rows,
    int hidden_dim
) {
    int row = blockIdx.x;
    if (row >= num_rows) return;

    const float* row_dy = dY + row * hidden_dim;
    const float* row_x = X + row * hidden_dim;
    float* row_dx = dX + row * hidden_dim;
    float r = rstd[row];

    // Compute sum(dy * gamma * x)
    float sum_dy_gamma_x = 0.0f;
    for (int i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        sum_dy_gamma_x += row_dy[i] * gamma[i] * row_x[i];
    }
    sum_dy_gamma_x = block_reduce_sum(sum_dy_gamma_x);

    __shared__ float s_factor;
    if (threadIdx.x == 0) {
        s_factor = sum_dy_gamma_x * (r * r * r) / (float)hidden_dim;
    }
    __syncthreads();

    float factor = s_factor;

    // Compute dX without any global atomic locking
    for (int i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        row_dx[i] = row_dy[i] * gamma[i] * r - row_x[i] * factor;
    }
}

// ==============================================================================
// 3. RMSNORM CUDA BACKWARD dGamma KERNEL (Column-wise reduction, Zero atomic contention)
// ==============================================================================
__global__ void rmsnorm_dgamma_backward_kernel(
    const float* __restrict__ dY,
    const float* __restrict__ X,
    const float* __restrict__ rstd,
    float* __restrict__ dgamma,
    int num_rows,
    int hidden_dim
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= hidden_dim) return;

    float acc_dgamma = 0.0f;
    #pragma unroll 4
    for (int row = 0; row < num_rows; ++row) {
        float dy = dY[row * hidden_dim + col];
        float x = X[row * hidden_dim + col];
        float r = rstd[row];
        acc_dgamma += dy * (x * r);
    }

    dgamma[col] += acc_dgamma;
}
#endif

void rmsnorm_forward(
    const Tensor& X,
    const Tensor& gamma,
    Tensor& Y,
    Tensor& rstd,
    float eps
) {
    int64_t hidden_dim = X.size(-1);
    int64_t num_rows = X.numel() / hidden_dim;

    if (X.device() == Device::CUDA) {
#ifdef __CUDACC__
        int threads = (hidden_dim >= 1024) ? 1024 : 256;
        int blocks = (int)num_rows;

        rmsnorm_forward_kernel<<<blocks, threads>>>(
            X.data_ptr<float>(),
            gamma.data_ptr<float>(),
            Y.data_ptr<float>(),
            rstd.data_ptr<float>(),
            (int)num_rows,
            (int)hidden_dim,
            eps
        );
        CUDA_CHECK(cudaGetLastError());
#endif
    } else {
        const float* x_ptr = X.data_ptr<float>();
        const float* g_ptr = gamma.data_ptr<float>();
        float* y_ptr = Y.data_ptr<float>();
        float* rstd_ptr = rstd.data_ptr<float>();

        #pragma omp parallel for
        for (int64_t r = 0; r < num_rows; ++r) {
            const float* rx = x_ptr + r * hidden_dim;
            float* ry = y_ptr + r * hidden_dim;

            float sum_sq = 0.0f;
            for (int64_t d = 0; d < hidden_dim; ++d) {
                sum_sq += rx[d] * rx[d];
            }
            float r_val = 1.0f / std::sqrt((sum_sq / (float)hidden_dim) + eps);
            rstd_ptr[r] = r_val;

            for (int64_t d = 0; d < hidden_dim; ++d) {
                ry[d] = rx[d] * r_val * g_ptr[d];
            }
        }
    }
}

void rmsnorm_backward(
    const Tensor& dY,
    const Tensor& X,
    const Tensor& gamma,
    const Tensor& rstd,
    Tensor& dX,
    Tensor& dgamma
) {
    int64_t hidden_dim = X.size(-1);
    int64_t num_rows = X.numel() / hidden_dim;

    if (X.device() == Device::CUDA) {
#ifdef __CUDACC__
        int threads = (hidden_dim >= 1024) ? 1024 : 256;
        int blocks = (int)num_rows;

        // 1. Compute dX (Row-wise parallel)
        rmsnorm_dx_backward_kernel<<<blocks, threads>>>(
            dY.data_ptr<float>(),
            X.data_ptr<float>(),
            gamma.data_ptr<float>(),
            rstd.data_ptr<float>(),
            dX.data_ptr<float>(),
            (int)num_rows,
            (int)hidden_dim
        );
        CUDA_CHECK(cudaGetLastError());

        // 2. Compute dgamma (Column-wise reduction, zero atomic contention!)
        int col_threads = 256;
        int col_blocks = (int)((hidden_dim + col_threads - 1) / col_threads);
        rmsnorm_dgamma_backward_kernel<<<col_blocks, col_threads>>>(
            dY.data_ptr<float>(),
            X.data_ptr<float>(),
            rstd.data_ptr<float>(),
            dgamma.data_ptr<float>(),
            (int)num_rows,
            (int)hidden_dim
        );
        CUDA_CHECK(cudaGetLastError());
#endif
    } else {
        const float* dy_ptr = dY.data_ptr<float>();
        const float* x_ptr = X.data_ptr<float>();
        const float* g_ptr = gamma.data_ptr<float>();
        const float* rstd_ptr = rstd.data_ptr<float>();
        float* dx_ptr = dX.data_ptr<float>();
        float* dg_ptr = dgamma.data_ptr<float>();

        #pragma omp parallel for
        for (int64_t r = 0; r < num_rows; ++r) {
            const float* r_dy = dy_ptr + r * hidden_dim;
            const float* r_x = x_ptr + r * hidden_dim;
            float* r_dx = dx_ptr + r * hidden_dim;
            float r_val = rstd_ptr[r];

            float sum_dy_g_x = 0.0f;
            for (int64_t d = 0; d < hidden_dim; ++d) {
                sum_dy_g_x += r_dy[d] * g_ptr[d] * r_x[d];
            }
            float factor = sum_dy_g_x * (r_val * r_val * r_val) / (float)hidden_dim;

            for (int64_t d = 0; d < hidden_dim; ++d) {
                r_dx[d] = r_dy[d] * g_ptr[d] * r_val - r_x[d] * factor;
            }
        }

        #pragma omp parallel for
        for (int64_t d = 0; d < hidden_dim; ++d) {
            float sum_dg = 0.0f;
            for (int64_t r = 0; r < num_rows; ++r) {
                sum_dg += dy_ptr[r * hidden_dim + d] * (x_ptr[r * hidden_dim + d] * rstd_ptr[r]);
            }
            #pragma omp atomic
            dg_ptr[d] += sum_dg;
        }
    }
}

} // namespace kernels
} // namespace singularity
