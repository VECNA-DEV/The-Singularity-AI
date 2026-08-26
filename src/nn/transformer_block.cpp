#include "singularity/nn/transformer_block.h"
#include "singularity/kernels/elementwise.cuh"

namespace singularity {
namespace nn {

TransformerBlock::TransformerBlock(
    int layer_id,
    int hidden_size,
    int intermediate_size,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    float rope_theta,
    float rms_norm_eps,
    Device device
) : layer_id_(layer_id),
    hidden_size_(hidden_size),
    rms_norm_eps_(rms_norm_eps),
    attention_(hidden_size, num_heads, num_kv_heads, head_dim, rope_theta, device),
    mlp_(hidden_size, intermediate_size, device) {
    
    input_norm_gamma_.name = "layers." + std::to_string(layer_id) + ".input_norm.weight";
    input_norm_gamma_.tensor = Tensor::ones({hidden_size}, DType::FLOAT32, device, true);

    post_attn_norm_gamma_.name = "layers." + std::to_string(layer_id) + ".post_attn_norm.weight";
    post_attn_norm_gamma_.tensor = Tensor::ones({hidden_size}, DType::FLOAT32, device, true);

    attention_.set_layer_id(layer_id);
    mlp_.set_layer_id(layer_id);
}

std::vector<Parameter*> TransformerBlock::parameters() {
    std::vector<Parameter*> params = { &input_norm_gamma_, &post_attn_norm_gamma_ };
    for (auto* p : attention_.parameters()) params.push_back(p);
    for (auto* p : mlp_.parameters()) params.push_back(p);
    return params;
}

Tensor TransformerBlock::forward(const Tensor& input, int start_pos, bool is_causal) {
    saved_input_ = input;
    int64_t B = input.size(0);
    int64_t S = input.size(1);

    // 1. Pre-RMSNorm 1
    Tensor normed_1(input.shape(), DType::FLOAT32, input.device());
    Tensor rstd_1({B, S}, DType::FLOAT32, input.device());
    kernels::rmsnorm_forward(input, input_norm_gamma_.tensor, normed_1, rstd_1, rms_norm_eps_);

    saved_input_normed_ = normed_1;
    saved_rstd_1_ = rstd_1;

    // 2. Attention
    Tensor attn_out = attention_.forward(normed_1, start_pos, is_causal);

    // 3. Fused Residual Add 1: mid = input + attn_out (CUDA Kernel on GPU, OpenMP on CPU)
    Tensor mid(input.shape(), DType::FLOAT32, input.device());
    kernels::elementwise_add(input, attn_out, mid);
    saved_mid_residual_ = mid;

    // 4. Pre-RMSNorm 2
    Tensor normed_2(input.shape(), DType::FLOAT32, input.device());
    Tensor rstd_2({B, S}, DType::FLOAT32, input.device());
    kernels::rmsnorm_forward(mid, post_attn_norm_gamma_.tensor, normed_2, rstd_2, rms_norm_eps_);

    saved_post_normed_ = normed_2;
    saved_rstd_2_ = rstd_2;

    // 5. SwiGLU MLP
    Tensor mlp_out = mlp_.forward(normed_2);

    // 6. Fused Residual Add 2: out = mid + mlp_out (CUDA Kernel on GPU, OpenMP on CPU)
    Tensor out(input.shape(), DType::FLOAT32, input.device());
    kernels::elementwise_add(mid, mlp_out, out);

    return out;
}

Tensor TransformerBlock::backward(const Tensor& dOutput, int start_pos, bool is_causal) {
    // 1. Backprop through SwiGLU MLP
    Tensor d_mlp_in = mlp_.backward(dOutput);

    // 2. Backprop through Pre-RMSNorm 2
    Tensor d_mid_norm(dOutput.shape(), DType::FLOAT32, dOutput.device());
    Tensor d_post_gamma = post_attn_norm_gamma_.tensor.grad_view();
    kernels::rmsnorm_backward(
        d_mlp_in,
        saved_mid_residual_,
        post_attn_norm_gamma_.tensor,
        saved_rstd_2_,
        d_mid_norm,
        d_post_gamma
    );

    // 3. Fused Gradient Accumulation: dMid = dOutput + d_mid_norm
    Tensor d_mid(dOutput.shape(), DType::FLOAT32, dOutput.device());
    kernels::elementwise_add(dOutput, d_mid_norm, d_mid);

    // 4. Backprop through Attention
    Tensor d_attn_in = attention_.backward(d_mid, start_pos, is_causal);

    // 5. Backprop through Pre-RMSNorm 1
    Tensor d_input_norm(dOutput.shape(), DType::FLOAT32, dOutput.device());
    Tensor d_input_gamma = input_norm_gamma_.tensor.grad_view();
    kernels::rmsnorm_backward(
        d_attn_in,
        saved_input_,
        input_norm_gamma_.tensor,
        saved_rstd_1_,
        d_input_norm,
        d_input_gamma
    );

    // 6. Fused Gradient Accumulation: dInput = dMid + d_input_norm
    Tensor dInput(dOutput.shape(), DType::FLOAT32, dOutput.device());
    kernels::elementwise_add(d_mid, d_input_norm, dInput);

    return dInput;
}

} // namespace nn
} // namespace singularity
