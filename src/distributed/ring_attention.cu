#include "singularity/distributed/ring_attention.h"
#include "singularity/kernels/flash_attention.cuh"
#include "singularity/kernels/elementwise.cuh"
#include <cmath>
#include <algorithm>

namespace singularity {
namespace distributed {

#ifdef __CUDACC__
__global__ void combine_online_softmax_kernel(
    float* __restrict__ local_Out,
    float* __restrict__ local_LSE,
    const float* __restrict__ step_Out,
    const float* __restrict__ step_LSE,
    int B, int S, int H, int D
) {
    int token_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_tokens = B * S * H;
    if (token_idx >= total_tokens) return;

    int b = token_idx / (S * H);
    int rem = token_idx % (S * H);
    int s = rem / H;
    int h = rem % H;

    int lse_idx = (b * H + h) * S + s;
    float m1 = local_LSE[lse_idx];
    float m2 = step_LSE[lse_idx];

    float m_new = fmaxf(m1, m2);
    float l1 = expf(m1 - m_new);
    float l2 = expf(m2 - m_new);
    float l_new = l1 + l2;

    local_LSE[lse_idx] = m_new + logf(l_new);

    float inv_l_new = 1.0f / l_new;
    int out_offset = ((b * S + s) * H + h) * D;

    #pragma unroll
    for (int d = 0; d < D; ++d) {
        float o1 = local_Out[out_offset + d];
        float o2 = step_Out[out_offset + d];
        local_Out[out_offset + d] = (l1 * o1 + l2 * o2) * inv_l_new;
    }
}
#endif

void combine_online_softmax(
    Tensor& local_Out,
    Tensor& local_LSE,
    const Tensor& step_Out,
    const Tensor& step_LSE
) {
    int64_t B = local_Out.size(0);
    int64_t S = local_Out.size(1);
    int64_t H = local_Out.size(2);
    int64_t D = local_Out.size(3);

    if (local_Out.device() == Device::CUDA) {
#ifdef __CUDACC__
        int total_tokens = static_cast<int>(B * S * H);
        int threads = 256;
        int blocks = (total_tokens + threads - 1) / threads;

        combine_online_softmax_kernel<<<blocks, threads>>>(
            local_Out.data_ptr<float>(),
            local_LSE.data_ptr<float>(),
            step_Out.data_ptr<float>(),
            step_LSE.data_ptr<float>(),
            (int)B, (int)S, (int)H, (int)D
        );
        CUDA_CHECK(cudaGetLastError());
#endif
    } else {
        float* l_out = local_Out.data_ptr<float>();
        float* l_lse = local_LSE.data_ptr<float>();
        const float* s_out = step_Out.data_ptr<float>();
        const float* s_lse = step_LSE.data_ptr<float>();

        #pragma omp parallel for collapse(3)
        for (int64_t b = 0; b < B; ++b) {
            for (int64_t h = 0; h < H; ++h) {
                for (int64_t s = 0; s < S; ++s) {
                    int64_t lse_idx = (b * H + h) * S + s;
                    float m1 = l_lse[lse_idx];
                    float m2 = s_lse[lse_idx];

                    float m_new = std::max(m1, m2);
                    float l1 = std::exp(m1 - m_new);
                    float l2 = std::exp(m2 - m_new);
                    float l_new = l1 + l2;

                    l_lse[lse_idx] = m_new + std::log(l_new);
                    float inv_l_new = 1.0f / l_new;

                    int64_t out_offset = ((b * S + s) * H + h) * D;
                    for (int64_t d = 0; d < D; ++d) {
                        float o1 = l_out[out_offset + d];
                        float o2 = s_out[out_offset + d];
                        l_out[out_offset + d] = (l1 * o1 + l2 * o2) * inv_l_new;
                    }
                }
            }
        }
    }
}

RingAttention::RingAttention(int ring_size, int rank)
    : ring_size_(ring_size), rank_(rank) {}

void RingAttention::forward(
    const Tensor& local_Q,
    const Tensor& local_K,
    const Tensor& local_V,
    Tensor& local_Out,
    Tensor& local_LSE,
    bool is_causal
) {
    if (ring_size_ <= 1) {
        kernels::flash_attention_forward(local_Q, local_K, local_V, local_Out, local_LSE, is_causal);
        return;
    }

    // Context Parallelism Ring Algorithm:
    // Step 0: Compute local attention on own K, V chunk
    kernels::flash_attention_forward(local_Q, local_K, local_V, local_Out, local_LSE, is_causal);

    // Steps 1 .. ring_size-1: Send K, V to (rank+1) % ring_size and receive from (rank-1) % ring_size
    Tensor curr_K = local_K.clone();
    Tensor curr_V = local_V.clone();

    int next_rank = (rank_ + 1) % ring_size_;
    int prev_rank = (rank_ - 1 + ring_size_) % ring_size_;

    for (int step = 1; step < ring_size_; ++step) {
        Tensor next_K(curr_K.shape(), curr_K.dtype(), curr_K.device());
        Tensor next_V(curr_V.shape(), curr_V.dtype(), curr_V.device());

        NCCLCommunicator::instance().send_recv_ring(curr_K, next_K, next_rank, prev_rank);
        NCCLCommunicator::instance().send_recv_ring(curr_V, next_V, next_rank, prev_rank);

        // Compute attention on shifted KV ring slice
        Tensor step_Out(local_Out.shape(), local_Out.dtype(), local_Out.device());
        Tensor step_LSE(local_LSE.shape(), local_LSE.dtype(), local_LSE.device());

        // For non-local KV chunks, is_causal applies based on rank offset
        int kv_rank = (rank_ - step + ring_size_) % ring_size_;
        bool step_causal = is_causal && (kv_rank == rank_);

        if (!is_causal || kv_rank <= rank_) {
            kernels::flash_attention_forward(local_Q, next_K, next_V, step_Out, step_LSE, step_causal);

            // Rescale and combine online softmax accumulators across ring chunks
            combine_online_softmax(local_Out, local_LSE, step_Out, step_LSE);
        }

        curr_K = std::move(next_K);
        curr_V = std::move(next_V);
    }
}

} // namespace distributed
} // namespace singularity
