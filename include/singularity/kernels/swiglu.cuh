#pragma once

#include "singularity/types.h"
#include "singularity/memory/tensor.h"

namespace singularity {
namespace kernels {

// SwiGLU Forward: Y = SiLU(Gate) * Up
void swiglu_forward(
    const Tensor& gate,     // [B, S, intermediate_dim]
    const Tensor& up,       // [B, S, intermediate_dim]
    Tensor& out             // [B, S, intermediate_dim]
);

// SwiGLU Backward: computes dGate and dUp from dOut
void swiglu_backward(
    const Tensor& dOut,     // [B, S, intermediate_dim]
    const Tensor& gate,     // [B, S, intermediate_dim]
    const Tensor& up,       // [B, S, intermediate_dim]
    Tensor& dGate,          // [B, S, intermediate_dim]
    Tensor& dUp             // [B, S, intermediate_dim]
);

} // namespace kernels
} // namespace singularity
