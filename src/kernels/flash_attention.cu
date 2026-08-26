#include "singularity/kernels/flash_attention.cuh"
#include <cmath>
#include <cfloat>
#include <algorithm>
#include <iostream>

namespace singularity {
namespace kernels {

#ifdef __CUDACC__
constexpr int TILE_BR = 32; // Block size for Queries (fits within 48KB/96KB smem limits)
constexpr int TILE_BC = 32; // Block size for Keys/Values
constexpr int MAX_HEAD_DIM = 128;

// ==============================================================================
// 1. CUDA FORWARD KERNEL (SRAM Tiling + Online Softmax)
// ==============================================================================
__global__ void flash_attention_forward_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ Out,
    float* __restrict__ LSE,
    int B, int S, int Hq, int Hkv, int D,
    float scale,
    bool is_causal
) {
    int q_tile_idx = blockIdx.x;
    int h_q = blockIdx.y;
    int b = blockIdx.z;

    int gqa_ratio = Hq / Hkv;
    int h_kv = h_q / gqa_ratio;

    int q_start = q_tile_idx * TILE_BR;
    if (q_start >= S) return;
    int q_len = min(TILE_BR, S - q_start);

    extern __shared__ float smem[];
    float* s_Q = smem;                                    // [TILE_BR, D]
    float* s_K = s_Q + TILE_BR * D;                       // [TILE_BC, D]
    float* s_V = s_K + TILE_BC * D;                       // [TILE_BC, D]

    int tid = threadIdx.x;
    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float acc_O[MAX_HEAD_DIM];
    #pragma unroll
    for (int d = 0; d < D; ++d) acc_O[d] = 0.0f;

    // Load Q tile into SRAM
    for (int i = tid; i < q_len * D; i += blockDim.x) {
        int row = i / D;
        int col = i % D;
        int global_q_idx = ((b * S + (q_start + row)) * Hq + h_q) * D + col;
        s_Q[row * D + col] = Q[global_q_idx];
    }
    __syncthreads();

    int max_kv_pos = is_causal ? min(S, q_start + q_len) : S;
    int num_kv_tiles = (max_kv_pos + TILE_BC - 1) / TILE_BC;

    for (int kv_tile_idx = 0; kv_tile_idx < num_kv_tiles; ++kv_tile_idx) {
        int kv_start = kv_tile_idx * TILE_BC;
        int kv_len = min(TILE_BC, S - kv_start);

        for (int i = tid; i < kv_len * D; i += blockDim.x) {
            int row = i / D;
            int col = i % D;
            int global_kv_idx = ((b * S + (kv_start + row)) * Hkv + h_kv) * D + col;
            s_K[row * D + col] = K[global_kv_idx];
            s_V[row * D + col] = V[global_kv_idx];
        }
        __syncthreads();

        if (tid < q_len) {
            int global_q_pos = q_start + tid;
            float local_max = -FLT_MAX;
            float S_row[TILE_BC];

            #pragma unroll 8
            for (int j = 0; j < kv_len; ++j) {
                int global_k_pos = kv_start + j;
                if (is_causal && global_k_pos > global_q_pos) {
                    S_row[j] = -FLT_MAX;
                } else {
                    float dot = 0.0f;
                    #pragma unroll
                    for (int d = 0; d < D; ++d) {
                        dot += s_Q[tid * D + d] * s_K[j * D + d];
                    }
                    float score = dot * scale;
                    S_row[j] = score;
                    local_max = fmaxf(local_max, score);
                }
            }

            if (local_max > -FLT_MAX + 1000.0f) {
                float m_new = fmaxf(m_i, local_max);
                float exp_old = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);
                float sum_exp = 0.0f;

                #pragma unroll 8
                for (int j = 0; j < kv_len; ++j) {
                    if (S_row[j] > -FLT_MAX + 1000.0f) {
                        float p = expf(S_row[j] - m_new);
                        sum_exp += p;
                        S_row[j] = p;
                    } else {
                        S_row[j] = 0.0f;
                    }
                }

                float l_new = exp_old * l_i + sum_exp;

                #pragma unroll
                for (int d = 0; d < D; ++d) {
                    float pv = 0.0f;
                    #pragma unroll 8
                    for (int j = 0; j < kv_len; ++j) {
                        pv += S_row[j] * s_V[j * D + d];
                    }
                    acc_O[d] = exp_old * acc_O[d] + pv;
                }

                m_i = m_new;
                l_i = l_new;
            }
        }
        __syncthreads();
    }

    if (tid < q_len) {
        int global_q_pos = q_start + tid;
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;

        for (int d = 0; d < D; ++d) {
            int global_out_idx = ((b * S + global_q_pos) * Hq + h_q) * D + d;
            Out[global_out_idx] = acc_O[d] * inv_l;
        }

        int lse_idx = (b * Hq + h_q) * S + global_q_pos;
        LSE[lse_idx] = (l_i > 0.0f) ? (m_i + logf(l_i)) : 0.0f;
    }
}

// ==============================================================================
// 2. ULTRA-FAST SRAM-TILED CUDA BACKWARD KERNEL (Shared Memory dK, dV & Register dQ)
// ==============================================================================
__global__ void flash_attention_backward_kernel(
    const float* __restrict__ dOut,
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ Out,
    const float* __restrict__ LSE,
    float* __restrict__ dQ,
    float* __restrict__ dK,
    float* __restrict__ dV,
    int B, int S, int Hq, int Hkv, int D,
    float scale,
    bool is_causal
) {
    int q_tile_idx = blockIdx.x;
    int h_q = blockIdx.y;
    int b = blockIdx.z;

    int gqa_ratio = Hq / Hkv;
    int h_kv = h_q / gqa_ratio;

    int q_start = q_tile_idx * TILE_BR;
    if (q_start >= S) return;
    int q_len = min(TILE_BR, S - q_start);

    extern __shared__ float smem[];
    float* s_Q    = smem;                             // [TILE_BR, D]
    float* s_dOut = s_Q + TILE_BR * D;                // [TILE_BR, D]
    float* s_K    = s_dOut + TILE_BR * D;             // [TILE_BC, D]
    float* s_V    = s_K + TILE_BC * D;                // [TILE_BC, D]
    float* s_dK   = s_V + TILE_BC * D;                // [TILE_BC, D]
    float* s_dV   = s_dK + TILE_BC * D;               // [TILE_BC, D]

    int tid = threadIdx.x;

    // Accumulate dQ in thread-local registers (ZERO atomic collisions!)
    float acc_dQ[MAX_HEAD_DIM];
    #pragma unroll
    for (int d = 0; d < D; ++d) acc_dQ[d] = 0.0f;

    // Load Q and dOut into Shared Memory
    for (int i = tid; i < q_len * D; i += blockDim.x) {
        int row = i / D;
        int col = i % D;
        int global_q_idx = ((b * S + (q_start + row)) * Hq + h_q) * D + col;
        s_Q[row * D + col] = Q[global_q_idx];
        s_dOut[row * D + col] = dOut[global_q_idx];
    }
    __syncthreads();

    // Compute Di = sum(dOut_i * Out_i) in registers directly from global memory Out
    float Di = 0.0f;
    float lse_val = 0.0f;
    if (tid < q_len) {
        int global_q_pos = q_start + tid;
        int lse_idx = (b * Hq + h_q) * S + global_q_pos;
        lse_val = LSE[lse_idx];

        int global_q_idx = ((b * S + global_q_pos) * Hq + h_q) * D;
        for (int d = 0; d < D; ++d) {
            Di += s_dOut[tid * D + d] * Out[global_q_idx + d];
        }
    }

    int max_kv_pos = is_causal ? min(S, q_start + q_len) : S;
    int num_kv_tiles = (max_kv_pos + TILE_BC - 1) / TILE_BC;

    // Iterate over KV tiles
    for (int kv_tile_idx = 0; kv_tile_idx < num_kv_tiles; ++kv_tile_idx) {
        int kv_start = kv_tile_idx * TILE_BC;
        int kv_len = min(TILE_BC, S - kv_start);

        // Load K, V and zero out s_dK, s_dV in Shared Memory
        for (int i = tid; i < kv_len * D; i += blockDim.x) {
            int row = i / D;
            int col = i % D;
            int global_kv_idx = ((b * S + (kv_start + row)) * Hkv + h_kv) * D + col;
            s_K[row * D + col] = K[global_kv_idx];
            s_V[row * D + col] = V[global_kv_idx];
            s_dK[row * D + col] = 0.0f;
            s_dV[row * D + col] = 0.0f;
        }
        __syncthreads();

        if (tid < q_len) {
            int global_q_pos = q_start + tid;

            #pragma unroll 4
            for (int j = 0; j < kv_len; ++j) {
                int global_k_pos = kv_start + j;
                if (is_causal && global_k_pos > global_q_pos) continue;

                // Reconstruct S_ij = (Q_i . K_j) * scale
                float dot = 0.0f;
                #pragma unroll
                for (int d = 0; d < D; ++d) {
                    dot += s_Q[tid * D + d] * s_K[j * D + d];
                }
                float S_ij = dot * scale;
                float P_ij = expf(S_ij - lse_val);

                // Accumulate dV in fast Shared Memory (Zero global atomic contention!)
                for (int d = 0; d < D; ++d) {
                    atomicAdd(&s_dV[j * D + d], P_ij * s_dOut[tid * D + d]);
                }

                // dP_ij = dOut_i . V_j
                float dP_ij = 0.0f;
                #pragma unroll
                for (int d = 0; d < D; ++d) {
                    dP_ij += s_dOut[tid * D + d] * s_V[j * D + d];
                }

                // dS_ij = P_ij * (dP_ij - Di) * scale
                float dS_ij = P_ij * (dP_ij - Di) * scale;

                // Accumulate dQ into thread-local register array (Zero global atomic contention!)
                #pragma unroll
                for (int d = 0; d < D; ++d) {
                    acc_dQ[d] += dS_ij * s_K[j * D + d];
                }

                // Accumulate dK in fast Shared Memory (Zero global atomic contention!)
                for (int d = 0; d < D; ++d) {
                    atomicAdd(&s_dK[j * D + d], dS_ij * s_Q[tid * D + d]);
                }
            }
        }
        __syncthreads();

        // Cooperatively flush s_dK and s_dV from Shared Memory to Global Memory (Single atomicAdd per block!)
        for (int i = tid; i < kv_len * D; i += blockDim.x) {
            int row = i / D;
            int col = i % D;
            int global_k_pos = kv_start + row;
            int global_kv_idx = ((b * S + global_k_pos) * Hkv + h_kv) * D + col;
            atomicAdd(&dK[global_kv_idx], s_dK[row * D + col]);
            atomicAdd(&dV[global_kv_idx], s_dV[row * D + col]);
        }
        __syncthreads();
    }

    // Write dQ once directly from thread registers to global memory!
    if (tid < q_len) {
        int global_q_pos = q_start + tid;
        int global_q_idx = ((b * S + global_q_pos) * Hq + h_q) * D;
        for (int d = 0; d < D; ++d) {
            dQ[global_q_idx + d] = acc_dQ[d];
        }
    }
}
#endif

void flash_attention_forward(
    const Tensor& Q,
    const Tensor& K,
    const Tensor& V,
    Tensor& Out,
    Tensor& LSE,
    bool is_causal,
    float softmax_scale
) {
    int64_t B = Q.size(0);
    int64_t S = Q.size(1);
    int64_t Hq = Q.size(2);
    int64_t D = Q.size(3);
    int64_t Hkv = K.size(2);

    if (softmax_scale == 0.0f) {
        softmax_scale = 1.0f / std::sqrt((float)D);
    }

    if (Q.device() == Device::CUDA) {
#ifdef __CUDACC__
        int num_q_tiles = (int)((S + TILE_BR - 1) / TILE_BR);
        dim3 grid(num_q_tiles, (unsigned int)Hq, (unsigned int)B);
        dim3 block(TILE_BR);

        size_t smem_bytes = (TILE_BR * D + 2 * TILE_BC * D) * sizeof(float);

        cudaFuncSetAttribute(
            flash_attention_forward_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem_bytes)
        );

        flash_attention_forward_kernel<<<grid, block, smem_bytes>>>(
            Q.data_ptr<float>(),
            K.data_ptr<float>(),
            V.data_ptr<float>(),
            Out.data_ptr<float>(),
            LSE.data_ptr<float>(),
            (int)B, (int)S, (int)Hq, (int)Hkv, (int)D,
            softmax_scale,
            is_causal
        );
        CUDA_CHECK(cudaGetLastError());
#endif
    } else {
        // Pure CPU Reference Implementation
        const float* q_ptr = Q.data_ptr<float>();
        const float* k_ptr = K.data_ptr<float>();
        const float* v_ptr = V.data_ptr<float>();
        float* out_ptr = Out.data_ptr<float>();
        float* lse_ptr = LSE.data_ptr<float>();

        int64_t gqa_ratio = Hq / Hkv;

        #pragma omp parallel for collapse(3)
        for (int64_t b = 0; b < B; ++b) {
            for (int64_t hq = 0; hq < Hq; ++hq) {
                for (int64_t i = 0; i < S; ++i) {
                    int64_t hkv = hq / gqa_ratio;
                    std::vector<float> scores(S, -1e30f);
                    float max_score = -1e30f;

                    for (int64_t j = 0; j < S; ++j) {
                        if (is_causal && j > i) continue;

                        float dot = 0.0f;
                        for (int64_t d = 0; d < D; ++d) {
                            int64_t q_idx = ((b * S + i) * Hq + hq) * D + d;
                            int64_t k_idx = ((b * S + j) * Hkv + hkv) * D + d;
                            dot += q_ptr[q_idx] * k_ptr[k_idx];
                        }
                        scores[j] = dot * softmax_scale;
                        if (scores[j] > max_score) max_score = scores[j];
                    }

                    float sum_exp = 0.0f;
                    for (int64_t j = 0; j < S; ++j) {
                        if (is_causal && j > i) {
                            scores[j] = 0.0f;
                        } else {
                            scores[j] = std::exp(scores[j] - max_score);
                            sum_exp += scores[j];
                        }
                    }

                    for (int64_t d = 0; d < D; ++d) {
                        float acc = 0.0f;
                        for (int64_t j = 0; j < S; ++j) {
                            if (is_causal && j > i) continue;
                            int64_t v_idx = ((b * S + j) * Hkv + hkv) * D + d;
                            acc += (scores[j] / sum_exp) * v_ptr[v_idx];
                        }
                        int64_t out_idx = ((b * S + i) * Hq + hq) * D + d;
                        out_ptr[out_idx] = acc;
                    }

                    int64_t lse_idx = (b * Hq + hq) * S + i;
                    lse_ptr[lse_idx] = max_score + std::log(sum_exp);
                }
            }
        }
    }
}

void flash_attention_backward(
    const Tensor& dOut,
    const Tensor& Q,
    const Tensor& K,
    const Tensor& V,
    const Tensor& Out,
    const Tensor& LSE,
    Tensor& dQ,
    Tensor& dK,
    Tensor& dV,
    bool is_causal,
    float softmax_scale
) {
    int64_t B = Q.size(0);
    int64_t S = Q.size(1);
    int64_t Hq = Q.size(2);
    int64_t D = Q.size(3);
    int64_t Hkv = K.size(2);

    if (softmax_scale == 0.0f) {
        softmax_scale = 1.0f / std::sqrt((float)D);
    }

    dQ.fill_(0.0f);
    dK.fill_(0.0f);
    dV.fill_(0.0f);

    if (Q.device() == Device::CUDA) {
#ifdef __CUDACC__
        int num_q_tiles = (int)((S + TILE_BR - 1) / TILE_BR);
        dim3 grid(num_q_tiles, (unsigned int)Hq, (unsigned int)B);
        dim3 block(TILE_BR);

        // s_Q, s_dOut: [TILE_BR, D] each (2 * TILE_BR * D)
        // s_K, s_V, s_dK, s_dV: [TILE_BC, D] each (4 * TILE_BC * D)
        size_t smem_bytes = (2 * TILE_BR * D + 4 * TILE_BC * D) * sizeof(float);

        cudaFuncSetAttribute(
            flash_attention_backward_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem_bytes)
        );

        flash_attention_backward_kernel<<<grid, block, smem_bytes>>>(
            dOut.data_ptr<float>(),
            Q.data_ptr<float>(),
            K.data_ptr<float>(),
            V.data_ptr<float>(),
            Out.data_ptr<float>(),
            LSE.data_ptr<float>(),
            dQ.data_ptr<float>(),
            dK.data_ptr<float>(),
            dV.data_ptr<float>(),
            (int)B, (int)S, (int)Hq, (int)Hkv, (int)D,
            softmax_scale,
            is_causal
        );
        CUDA_CHECK(cudaGetLastError());
#endif
    } else {
        // Pure CPU Reference Implementation
        const float* q_ptr = Q.data_ptr<float>();
        const float* k_ptr = K.data_ptr<float>();
        const float* v_ptr = V.data_ptr<float>();
        const float* out_ptr = Out.data_ptr<float>();
        const float* dout_ptr = dOut.data_ptr<float>();
        const float* lse_ptr = LSE.data_ptr<float>();

        float* dq_ptr = dQ.data_ptr<float>();
        float* dk_ptr = dK.data_ptr<float>();
        float* dv_ptr = dV.data_ptr<float>();

        int64_t gqa_ratio = Hq / Hkv;

        #pragma omp parallel for collapse(3)
        for (int64_t b = 0; b < B; ++b) {
            for (int64_t hq = 0; hq < Hq; ++hq) {
                for (int64_t i = 0; i < S; ++i) {
                    int64_t hkv = hq / gqa_ratio;
                    int64_t lse_idx = (b * Hq + hq) * S + i;
                    float lse_val = lse_ptr[lse_idx];

                    float Di = 0.0f;
                    for (int64_t d = 0; d < D; ++d) {
                        int64_t idx = ((b * S + i) * Hq + hq) * D + d;
                        Di += dout_ptr[idx] * out_ptr[idx];
                    }

                    for (int64_t j = 0; j < S; ++j) {
                        if (is_causal && j > i) continue;

                        float dot = 0.0f;
                        for (int64_t d = 0; d < D; ++d) {
                            int64_t q_idx = ((b * S + i) * Hq + hq) * D + d;
                            int64_t k_idx = ((b * S + j) * Hkv + hkv) * D + d;
                            dot += q_ptr[q_idx] * k_ptr[k_idx];
                        }
                        float S_ij = dot * softmax_scale;
                        float P_ij = std::exp(S_ij - lse_val);

                        for (int64_t d = 0; d < D; ++d) {
                            int64_t v_idx = ((b * S + j) * Hkv + hkv) * D + d;
                            int64_t dout_idx = ((b * S + i) * Hq + hq) * D + d;
                            #pragma omp atomic
                            dv_ptr[v_idx] += P_ij * dout_ptr[dout_idx];
                        }

                        float dP_ij = 0.0f;
                        for (int64_t d = 0; d < D; ++d) {
                            int64_t dout_idx = ((b * S + i) * Hq + hq) * D + d;
                            int64_t v_idx = ((b * S + j) * Hkv + hkv) * D + d;
                            dP_ij += dout_ptr[dout_idx] * v_ptr[v_idx];
                        }

                        float dS_ij = P_ij * (dP_ij - Di) * softmax_scale;

                        for (int64_t d = 0; d < D; ++d) {
                            int64_t q_idx = ((b * S + i) * Hq + hq) * D + d;
                            int64_t k_idx = ((b * S + j) * Hkv + hkv) * D + d;
                            #pragma omp atomic
                            dq_ptr[q_idx] += dS_ij * k_ptr[k_idx];
                            #pragma omp atomic
                            dk_ptr[k_idx] += dS_ij * q_ptr[q_idx];
                        }
                    }
                }
            }
        }
    }
}

} // namespace kernels
} // namespace singularity
