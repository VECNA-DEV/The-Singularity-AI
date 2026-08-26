#include "singularity/nn/mlp.h"
#include "singularity/kernels/elementwise.cuh"

namespace singularity {
namespace nn {

MLP::MLP(int hidden_size, int intermediate_size, Device device)
    : hidden_size_(hidden_size),
      intermediate_size_(intermediate_size),
      w_gate_(hidden_size, intermediate_size, device),
      w_up_(hidden_size, intermediate_size, device),
      w_down_(intermediate_size, hidden_size, device) {}

Tensor MLP::forward(const Tensor& input) {
    // 1. Projections
    Tensor gate = w_gate_.forward(input); // [B, S, intermediate_size]
    Tensor up = w_up_.forward(input);     // [B, S, intermediate_size]

    saved_gate_ = gate;
    saved_up_ = up;

    // 2. Fused SwiGLU activation
    Tensor act_out(gate.shape(), DType::FLOAT32, input.device());
    kernels::swiglu_forward(gate, up, act_out);

    // 3. Down projection
    Tensor output = w_down_.forward(act_out);
    return output;
}

Tensor MLP::backward(const Tensor& dOutput) {
    // 1. Backward through down projection
    Tensor d_act_out = w_down_.backward(dOutput);

    // 2. Backward through SwiGLU activation
    Tensor dGate(saved_gate_.shape(), DType::FLOAT32, dOutput.device());
    Tensor dUp(saved_up_.shape(), DType::FLOAT32, dOutput.device());

    kernels::swiglu_backward(d_act_out, saved_gate_, saved_up_, dGate, dUp);

    // 3. Backward through gate and up projections
    Tensor dX_gate = w_gate_.backward(dGate);
    Tensor dX_up = w_up_.backward(dUp);

    // 4. Fused GPU Accumulation: dInput = dX_gate + dX_up (CUDA Kernel on GPU, OpenMP on CPU)
    Tensor dInput(dX_gate.shape(), DType::FLOAT32, dOutput.device());
    kernels::elementwise_add(dX_gate, dX_up, dInput);

    return dInput;
}

} // namespace nn
} // namespace singularity
