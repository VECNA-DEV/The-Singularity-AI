#pragma once

#include "singularity/nn/module.h"
#include "singularity/nn/linear.h"
#include "singularity/kernels/flash_attention.cuh"
#include "singularity/kernels/rope.cuh"

namespace singularity {
namespace nn {

class Attention : public Module {
public:
    Attention(
        int hidden_size,
        int num_heads,
        int num_kv_heads,
        int head_dim,
        float rope_theta = 500000.0f,
        Device device = Device::CUDA
    );

    Tensor forward(const Tensor& input, int start_pos = 0, bool is_causal = true);
    Tensor backward(const Tensor& dOutput, int start_pos = 0, bool is_causal = true);

    std::vector<Parameter*> parameters() override {
        return { &wq_.weight_param(), &wk_.weight_param(), &wv_.weight_param(), &wo_.weight_param() };
    }

    void set_layer_id(int layer_id) {
        wq_.set_name("layers." + std::to_string(layer_id) + ".attention.wq.weight");
        wk_.set_name("layers." + std::to_string(layer_id) + ".attention.wk.weight");
        wv_.set_name("layers." + std::to_string(layer_id) + ".attention.wv.weight");
        wo_.set_name("layers." + std::to_string(layer_id) + ".attention.wo.weight");
    }

private:
    struct InternalLinear : public Linear {
        using Linear::Linear;
        Parameter& weight_param() { return *parameters()[0]; }
    };

    int hidden_size_;
    int num_heads_;
    int num_kv_heads_;
    int head_dim_;
    float rope_theta_;

    InternalLinear wq_;
    InternalLinear wk_;
    InternalLinear wv_;
    InternalLinear wo_;

    // Tensors cached for backward pass
    Tensor saved_q_rope_;
    Tensor saved_k_rope_;
    Tensor saved_v_;
    Tensor saved_attn_out_;
    Tensor saved_lse_;
};

} // namespace nn
} // namespace singularity
