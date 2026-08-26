#pragma once

#include "singularity/types.h"
#include "singularity/memory/tensor.h"

namespace singularity {
namespace kernels {

// RMSNorm Forward: Y = (X * rstd) * gamma
// Saves rstd: [B, S] for backward pass
void rmsnorm_forward(
    const Tensor& X,        // [B, S, hidden_dim]
    const Tensor& gamma,    // [hidden_dim]
    Tensor& Y,              // [B, S, hidden_dim]
    Tensor& rstd,           // [B, S]
    float eps = 1e-5f
);

// RMSNorm Backward: computes dX and accumulates dGamma
void rmsnorm_backward(
    const Tensor& dY,       // [B, S, hidden_dim]
    const Tensor& X,        // [B, S, hidden_dim]
    const Tensor& gamma,    // [hidden_dim]
    const Tensor& rstd,     // [B, S]
    Tensor& dX,             // [B, S, hidden_dim]
    Tensor& dgamma          // [hidden_dim]
);

} // namespace kernels
} // namespace singularity
