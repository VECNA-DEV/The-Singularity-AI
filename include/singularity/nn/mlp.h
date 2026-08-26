#pragma once

#include "singularity/nn/module.h"
#include "singularity/nn/linear.h"
#include "singularity/kernels/swiglu.cuh"

namespace singularity {
namespace nn {

class MLP : public Module {
public:
    MLP(int hidden_size, int intermediate_size, Device device = Device::CUDA);

    Tensor forward(const Tensor& input);
    Tensor backward(const Tensor& dOutput);

    std::vector<Parameter*> parameters() override {
        return { &w_gate_.weight_param(), &w_up_.weight_param(), &w_down_.weight_param() };
    }

    void set_layer_id(int layer_id) {
        w_gate_.set_name("layers." + std::to_string(layer_id) + ".mlp.w_gate.weight");
        w_up_.set_name("layers." + std::to_string(layer_id) + ".mlp.w_up.weight");
        w_down_.set_name("layers." + std::to_string(layer_id) + ".mlp.w_down.weight");
    }

private:
    struct InternalLinear : public Linear {
        using Linear::Linear;
        Parameter& weight_param() { return *parameters()[0]; }
    };

    int hidden_size_;
    int intermediate_size_;

    InternalLinear w_gate_;
    InternalLinear w_up_;
    InternalLinear w_down_;

    Tensor saved_gate_;
    Tensor saved_up_;
};

} // namespace nn
} // namespace singularity
