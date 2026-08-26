#include "singularity/nn/linear.h"
#include <cmath>

namespace singularity {
namespace nn {

Linear::Linear(int in_features, int out_features, Device device)
    : in_features_(in_features), out_features_(out_features) {
    // Kaiming / Xavier normal initialization
    float std_dev = 1.0f / std::sqrt((float)in_features);
    weight_param_.name = "weight";
    weight_param_.tensor = Tensor::randn({out_features, in_features}, 0.0f, std_dev, DType::FLOAT32, device, true);
}

Tensor Linear::forward(const Tensor& input) {
    saved_input_ = input;

    int64_t B = input.size(0);
    int64_t S = input.size(1);
    int64_t total_tokens = B * S;

    Tensor X_2d = input.view({total_tokens, in_features_});
    
    // Allocate the OWNING output tensor first, then create a view for GEMM execution.
    // This eliminates dangling pointer destruction when returning from forward().
    Tensor output({B, S, out_features_}, DType::FLOAT32, input.device(), input.requires_grad());
    Tensor Y_2d = output.view({total_tokens, out_features_});

    // Y = X @ W^T
    kernels::gemm_forward(X_2d, weight_param_.tensor, Y_2d, false, true, 1.0f, 0.0f);

    return output;
}

Tensor Linear::backward(const Tensor& dOutput) {
    int64_t B = dOutput.size(0);
    int64_t S = dOutput.size(1);
    int64_t total_tokens = B * S;

    Tensor dY_2d = dOutput.view({total_tokens, out_features_});
    Tensor X_2d = saved_input_.view({total_tokens, in_features_});

    // Allocate OWNING dInput tensor first, then create a view for GEMM execution.
    Tensor dInput({B, S, in_features_}, DType::FLOAT32, dOutput.device(), false);
    Tensor dX_2d = dInput.view({total_tokens, in_features_});

    // 1. dX = dY @ W
    kernels::gemm_forward(dY_2d, weight_param_.tensor, dX_2d, false, false, 1.0f, 0.0f);

    // 2. Accumulate weight gradient: dW += dY^T @ X directly into gradient buffer
    Tensor dW = weight_param_.tensor.grad_view();
    kernels::gemm_forward(dY_2d, X_2d, dW, true, false, 1.0f, 1.0f);

    return dInput;
}

} // namespace nn
} // namespace singularity
