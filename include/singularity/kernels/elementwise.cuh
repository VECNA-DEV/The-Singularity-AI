#pragma once

#include "singularity/memory/tensor.h"

namespace singularity {
namespace kernels {

// Elementwise Add: C = A + B
void elementwise_add(const Tensor& A, const Tensor& B, Tensor& C);

// Elementwise Accumulate In-Place: A += B
void elementwise_accumulate(Tensor& A, const Tensor& B);

// Elementwise Scale In-Place: A *= scale
void elementwise_scale(Tensor& A, float scale);

} // namespace kernels
} // namespace singularity
