#pragma once

#include "singularity/types.h"
#include "singularity/memory/tensor.h"

namespace singularity {
namespace kernels {

// Fused AdamW Parameter Update:
// Updates params, m (first momentum), v (second momentum) in-place
void adamw_step(
    Tensor& params,
    const Tensor& grads,
    Tensor& exp_avg,        // m
    Tensor& exp_avg_sq,     // v
    float lr,
    float beta1 = 0.9f,
    float beta2 = 0.95f,
    float eps = 1e-8f,
    float weight_decay = 0.1f,
    int step = 1
);

} // namespace kernels
} // namespace singularity
