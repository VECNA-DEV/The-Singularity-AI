#pragma once

#include "singularity/nn/module.h"
#include "singularity/kernels/gemm.cuh"

namespace singularity {
namespace nn {

class Linear : public Module {
public:
    Linear(int in_features, int out_features, Device device = Device::CUDA);

    Tensor forward(const Tensor& input);
    Tensor backward(const Tensor& dOutput);

    std::vector<Parameter*> parameters() override {
        return { &weight_param_ };
    }

    Tensor& weight() { return weight_param_.tensor; }
    const Tensor& weight() const { return weight_param_.tensor; }
    void set_name(const std::string& name) { weight_param_.name = name; }

private:
    int in_features_;
    int out_features_;
    Parameter weight_param_;
    Tensor saved_input_;
};

} // namespace nn
} // namespace singularity
