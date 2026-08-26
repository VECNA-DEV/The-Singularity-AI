#include "singularity/kernels/cross_entropy.cuh"
#include <cmath>
#include <vector>
#include <cfloat>

namespace singularity {
namespace kernels {

#ifdef __CUDACC__
__device__ inline float block_reduce_max(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % 32;
    int wid = threadIdx.x / 32;

    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    }

    if (lane == 0) shared[wid] = val;
    __syncthreads();

    val = (threadIdx.x < blockDim.x / 32) ? shared[lane] : -FLT_MAX;
    if (wid == 0) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
        }
    }
    return val;
}

__device__ inline float block_reduce_sum_ce(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % 32;
    int wid = threadIdx.x / 32;

    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }

    if (lane == 0) shared[wid] = val;
    __syncthreads();

    val = (threadIdx.x < blockDim.x / 32) ? shared[lane] : 0.0f;
    if (wid == 0) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            val += __shfl_down_sync(0xffffffff, val, offset);
        }
    }
    return val;
}

__global__ void cross_entropy_kernel(
    const float* __restrict__ logits,
    const int32_t* __restrict__ targets,
    float* __restrict__ dLogits,
    float* __restrict__ per_token_losses,
    int N,
    int V,
    float inv_valid_tokens
) {
    int row = blockIdx.x;
    if (row >= N) return;

    const float* row_logits = logits + row * V;
    float* row_dlogits = dLogits + row * V;
    int target_id = targets[row];

    // Check for ignore_index / padding mask
    if (target_id < 0 || target_id >= V) {
        if (threadIdx.x == 0) per_token_losses[row] = 0.0f;
        for (int i = threadIdx.x; i < V; i += blockDim.x) {
            row_dlogits[i] = 0.0f;
        }
        return;
    }

    // 1. Find row max
    float local_max = -FLT_MAX;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        local_max = fmaxf(local_max, row_logits[i]);
    }
    float max_val = block_reduce_max(local_max);
    __shared__ float s_max;
    if (threadIdx.x == 0) s_max = max_val;
    __syncthreads();
    max_val = s_max;

    // 2. Compute sum of exp(z - max)
    float local_sum_exp = 0.0f;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        local_sum_exp += expf(row_logits[i] - max_val);
    }
    float sum_exp = block_reduce_sum_ce(local_sum_exp);
    __shared__ float s_sum_exp;
    if (threadIdx.x == 0) s_sum_exp = sum_exp;
    __syncthreads();
    sum_exp = s_sum_exp;

    // 3. Loss = log(sum_exp) - (logits[target] - max)
    if (threadIdx.x == 0) {
        float target_val = row_logits[target_id];
        per_token_losses[row] = logf(sum_exp) - (target_val - max_val);
    }

    // 4. Gradient dL/dz_i = (softmax(z_i) - (i == target)) / N_valid
    float inv_sum_exp = 1.0f / sum_exp;

    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        float p = expf(row_logits[i] - max_val) * inv_sum_exp;
        float indicator = (i == target_id) ? 1.0f : 0.0f;
        row_dlogits[i] = (p - indicator) * inv_valid_tokens;
    }
}
#endif

float cross_entropy_forward_backward(
    const Tensor& logits,
    const Tensor& targets,
    Tensor& dLogits
) {
    int64_t V = logits.size(-1);
    int64_t N = logits.numel() / V;

    // Count valid non-padding tokens across batch
    Tensor host_targets = targets.to(Device::CPU);
    const int32_t* host_tgt_ptr = host_targets.data_ptr<int32_t>();
    int valid_tokens = 0;
    for (int64_t i = 0; i < N; ++i) {
        if (host_tgt_ptr[i] >= 0 && host_tgt_ptr[i] < V) {
            valid_tokens++;
        }
    }
    float inv_valid_tokens = (valid_tokens > 0) ? (1.0f / static_cast<float>(valid_tokens)) : 0.0f;

    if (logits.device() == Device::CUDA) {
#ifdef __CUDACC__
        Tensor per_token_losses({N}, DType::FLOAT32, Device::CUDA);

        int threads = (V >= 1024) ? 1024 : 256;
        cross_entropy_kernel<<<(unsigned int)N, threads>>>(
            logits.data_ptr<float>(),
            targets.data_ptr<int32_t>(),
            dLogits.data_ptr<float>(),
            per_token_losses.data_ptr<float>(),
            (int)N,
            (int)V,
            inv_valid_tokens
        );
        CUDA_CHECK(cudaGetLastError());

        Tensor host_losses = per_token_losses.to(Device::CPU);
        const float* loss_ptr = host_losses.data_ptr<float>();
        float total_loss = 0.0f;
        for (int64_t i = 0; i < N; ++i) {
            if (host_tgt_ptr[i] >= 0 && host_tgt_ptr[i] < V) {
                total_loss += loss_ptr[i];
            }
        }
        return (valid_tokens > 0) ? (total_loss / valid_tokens) : 0.0f;
#else
        return 0.0f;
#endif
    } else {
        // Pure CPU Implementation
        const float* log_ptr = logits.data_ptr<float>();
        const int32_t* tgt_ptr = targets.data_ptr<int32_t>();
        float* dlog_ptr = dLogits.data_ptr<float>();

        float total_loss = 0.0f;

        #pragma omp parallel for reduction(+:total_loss)
        for (int64_t row = 0; row < N; ++row) {
            int32_t target_id = tgt_ptr[row];
            if (target_id < 0 || target_id >= V) {
                for (int64_t i = 0; i < V; ++i) {
                    dlog_ptr[row * V + i] = 0.0f;
                }
                continue;
            }

            const float* row_logits = log_ptr + row * V;
            float* row_dlogits = dlog_ptr + row * V;

            float max_val = -1e30f;
            for (int64_t i = 0; i < V; ++i) {
                if (row_logits[i] > max_val) max_val = row_logits[i];
            }

            float sum_exp = 0.0f;
            for (int64_t i = 0; i < V; ++i) {
                sum_exp += std::exp(row_logits[i] - max_val);
            }

            float loss = std::log(sum_exp) - (row_logits[target_id] - max_val);
            total_loss += loss;

            float inv_sum_exp = 1.0f / sum_exp;

            for (int64_t i = 0; i < V; ++i) {
                float p = std::exp(row_logits[i] - max_val) * inv_sum_exp;
                float indicator = (i == target_id) ? 1.0f : 0.0f;
                row_dlogits[i] = (p - indicator) * inv_valid_tokens;
            }
        }

        return (valid_tokens > 0) ? (total_loss / valid_tokens) : 0.0f;
    }
}

} // namespace kernels
} // namespace singularity
