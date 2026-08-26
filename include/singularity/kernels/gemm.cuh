#pragma once

#include "singularity/types.h"
#include "singularity/memory/tensor.h"

namespace singularity {
namespace kernels {

// C = alpha * (A @ B) + beta * C
// A: [M, K], B: [K, N], C: [M, N] (Row-major)
void gemm_forward(
    const Tensor& A,
    const Tensor& B,
    Tensor& C,
    bool transA = false,
    bool transB = false,
    float alpha = 1.0f,
    float beta = 0.0f
);

// Backward for Linear: dX = dY @ W^T, dW = X^T @ dY
void linear_backward(
    const Tensor& X,      // [B*S, in_features]
    const Tensor& W,      // [out_features, in_features]
    const Tensor& dY,     // [B*S, out_features]
    Tensor& dX,           // [B*S, in_features]
    Tensor& dW            // [out_features, in_features]
);

} // namespace kernels
} // namespace singularity
