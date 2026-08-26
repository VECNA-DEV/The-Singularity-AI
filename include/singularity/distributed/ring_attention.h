#pragma once

#include "singularity/types.h"
#include "singularity/memory/tensor.h"
#include "singularity/distributed/nccl_comm.h"

namespace singularity {
namespace distributed {

class RingAttention {
public:
    RingAttention(int ring_size, int rank);

    // Forward pass for 128k context split across `ring_size` GPUs
    // Q, K, V are local sequence chunks [B, S / ring_size, num_heads, head_dim]
    void forward(
        const Tensor& local_Q,
        const Tensor& local_K,
        const Tensor& local_V,
        Tensor& local_Out,
        Tensor& local_LSE,
        bool is_causal = true
    );

private:
    int ring_size_;
    int rank_;
};

} // namespace distributed
} // namespace singularity
