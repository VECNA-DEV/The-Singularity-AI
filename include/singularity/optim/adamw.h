#pragma once

#include "singularity/optim/optimizer.h"
#include "singularity/kernels/adamw.cuh"
#include <vector>
#include <cmath>

namespace singularity {
namespace optim {

class AdamW : public Optimizer {
public:
    AdamW(
        const std::vector<nn::Parameter*>& params,
        float lr = 3e-4f,
        float beta1 = 0.9f,
        float beta2 = 0.95f,
        float eps = 1e-8f,
        float weight_decay = 0.1f
    );

    void step() override;
    void zero_grad() override;
    void clip_grad_norm(float max_norm) override;

    void set_lr(float lr) override { lr_ = lr; }
    float get_lr() const override { return lr_; }

    // Update learning rate according to cosine schedule with warmup
    void update_lr_schedule(int current_step, int warmup_steps, int max_steps, float min_lr);

    int current_step() const { return step_count_; }

private:
    std::vector<nn::Parameter*> params_;
    float base_lr_;
    float lr_;
    float beta1_;
    float beta2_;
    float eps_;
    float weight_decay_;
    int step_count_ = 0;

    std::vector<Tensor> exp_avg_;    // First momentum m
    std::vector<Tensor> exp_avg_sq_; // Second momentum v
};

} // namespace optim
} // namespace singularity
