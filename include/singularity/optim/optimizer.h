#pragma once

#include "singularity/types.h"
#include "singularity/nn/module.h"
#include <vector>

namespace singularity {
namespace optim {

class Optimizer {
public:
    virtual ~Optimizer() = default;
    virtual void step() = 0;
    virtual void zero_grad() = 0;
    virtual void clip_grad_norm(float max_norm) = 0;
    virtual void set_lr(float lr) = 0;
    virtual float get_lr() const = 0;
};

} // namespace optim
} // namespace singularity
