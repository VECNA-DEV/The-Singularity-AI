#include "singularity/optim/adamw.h"
#include "singularity/kernels/elementwise.cuh"
#include <cmath>
#include <iostream>

namespace singularity {
namespace optim {

AdamW::AdamW(
    const std::vector<nn::Parameter*>& params,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay
) : params_(params), base_lr_(lr), lr_(lr), beta1_(beta1), beta2_(beta2), eps_(eps), weight_decay_(weight_decay) {
    
    exp_avg_.reserve(params_.size());
    exp_avg_sq_.reserve(params_.size());

    for (auto* p : params_) {
        exp_avg_.push_back(Tensor::zeros(p->tensor.shape(), DType::FLOAT32, p->tensor.device()));
        exp_avg_sq_.push_back(Tensor::zeros(p->tensor.shape(), DType::FLOAT32, p->tensor.device()));
    }
}

void AdamW::zero_grad() {
    for (auto* p : params_) {
        p->tensor.zero_grad();
    }
}

void AdamW::clip_grad_norm(float max_norm) {
    if (max_norm <= 0.0f) return;

    double total_norm_sq = 0.0;

    for (auto* p : params_) {
        if (!p->tensor.grad_ptr<float>()) continue;
        if (p->tensor.device() == Device::CPU) {
            const float* g_ptr = p->tensor.grad_ptr<float>();
            for (int64_t i = 0; i < p->tensor.numel(); ++i) {
                float g = g_ptr[i];
                total_norm_sq += g * g;
            }
        } else {
            // For GPU, download gradient buffer to CPU for global norm aggregation
            Tensor grad_v = p->tensor.grad_view();
            Tensor host_grad = grad_v.to(Device::CPU);
            const float* g_ptr = host_grad.data_ptr<float>();
            for (int64_t i = 0; i < host_grad.numel(); ++i) {
                float g = g_ptr[i];
                total_norm_sq += g * g;
            }
        }
    }

    float total_norm = std::sqrt(static_cast<float>(total_norm_sq));
    if (total_norm > max_norm) {
        float scale = max_norm / (total_norm + 1e-6f);
        for (auto* p : params_) {
            if (!p->tensor.grad_ptr<float>()) continue;
            Tensor d_grad = p->tensor.grad_view();
            kernels::elementwise_scale(d_grad, scale); // Scales gradients safely on GPU or CPU without touching weights!
        }
    }
}

void AdamW::step() {
    step_count_++;

    for (size_t i = 0; i < params_.size(); ++i) {
        auto* p = params_[i];
        if (!p->tensor.grad_ptr<float>()) continue;

        // Skip weight decay on 1D normalization scales/biases
        float wd = (p->tensor.dim() == 1) ? 0.0f : weight_decay_;

        Tensor grad_tensor = p->tensor.grad_view();

        kernels::adamw_step(
            p->tensor,
            grad_tensor,
            exp_avg_[i],
            exp_avg_sq_[i],
            lr_,
            beta1_,
            beta2_,
            eps_,
            wd,
            step_count_
        );
    }
}

void AdamW::update_lr_schedule(int step, int warmup_steps, int total_steps, float min_lr) {
    if (step < warmup_steps) {
        lr_ = min_lr + (base_lr_ - min_lr) * (static_cast<float>(step) / static_cast<float>(warmup_steps));
    } else if (step <= total_steps) {
        float progress = static_cast<float>(step - warmup_steps) / static_cast<float>(total_steps - warmup_steps);
        lr_ = min_lr + 0.5f * (base_lr_ - min_lr) * (1.0f + std::cos(progress * 3.141592653589793f));
    } else {
        lr_ = min_lr;
    }
}

} // namespace optim
} // namespace singularity
