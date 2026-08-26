#pragma once

#include "singularity/types.h"
#include "singularity/memory/tensor.h"
#include <vector>
#include <string>
#include <memory>

namespace singularity {
namespace nn {

struct Parameter {
    std::string name;
    Tensor tensor;
};

class Module {
public:
    virtual ~Module() = default;

    virtual std::vector<Parameter*> parameters() = 0;

    void zero_grad() {
        for (auto* p : parameters()) {
            p->tensor.zero_grad();
        }
    }
};

} // namespace nn
} // namespace singularity
