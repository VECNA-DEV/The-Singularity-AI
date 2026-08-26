#pragma once

#include "singularity/nn/module.h"
#include "singularity/nn/attention.h"
#include "singularity/nn/mlp.h"
#include "singularity/kernels/rmsnorm.cuh"

namespace singularity {
namespace nn {

class TransformerBlock : public Module {
public:
    TransformerBlock(
        int layer_id,
        int hidden_size,
        int intermediate_size,
        int num_heads,
        int num_kv_heads,
        int head_dim,
        float rope_theta = 500000.0f,
        float rms_norm_eps = 1e-5f,
        Device device = Device::CUDA
    );

    Tensor forward(const Tensor& input, int start_pos = 0, bool is_causal = true);
    Tensor backward(const Tensor& dOutput, int start_pos = 0, bool is_causal = true);

    std::vector<Parameter*> parameters() override;

private:
    int layer_id_;
    int hidden_size_;
    float rms_norm_eps_;

    Parameter input_norm_gamma_;
    Attention attention_;

    Parameter post_attn_norm_gamma_;
    MLP mlp_;

    // Cached activations for backward pass
    Tensor saved_input_;
    Tensor saved_input_normed_;
    Tensor saved_rstd_1_;
    Tensor saved_mid_residual_;
    Tensor saved_post_normed_;
    Tensor saved_rstd_2_;
};

} // namespace nn
} // namespace singularity
