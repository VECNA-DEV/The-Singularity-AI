#pragma once

#include "singularity/types.h"
#include "singularity/memory/tensor.h"

namespace singularity {
namespace kernels {

// RoPE Forward: In-place or Out-of-place rotation on Q and K tensors
// Tensor shape: [B, S, num_heads, head_dim]
void rope_forward(
    const Tensor& input,        // [B, S, num_heads, head_dim]
    Tensor& output,             // [B, S, num_heads, head_dim]
    int start_pos = 0,
    float theta_base = 500000.0f
);

// RoPE Backward: computes dX from dY
void rope_backward(
    const Tensor& dY,           // [B, S, num_heads, head_dim]
    Tensor& dX,                 // [B, S, num_heads, head_dim]
    int start_pos = 0,
    float theta_base = 500000.0f
);

} // namespace kernels
} // namespace singularity
