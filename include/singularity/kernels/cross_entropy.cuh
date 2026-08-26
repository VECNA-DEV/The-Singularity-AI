#pragma once

#include "singularity/types.h"
#include "singularity/memory/tensor.h"

namespace singularity {
namespace kernels {

// Fused Cross-Entropy Forward and Backward
// Returns scalar loss, writes gradients into dLogits
float cross_entropy_forward_backward(
    const Tensor& logits,       // [N, vocab_size] where N = B * S
    const Tensor& targets,      // [N] (INT32 or INT64 target token IDs)
    Tensor& dLogits             // [N, vocab_size] gradient output buffer
);

} // namespace kernels
} // namespace singularity
