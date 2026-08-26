#pragma once

#include "singularity/types.h"
#include "singularity/memory/tensor.h"

namespace singularity {
namespace inference {

struct SamplingParams {
    float temperature = 0.7f;
    float top_p = 0.9f;
    int top_k = 40;
    int max_tokens = 128;
    float repetition_penalty = 1.1f;
};

class Sampler {
public:
    Sampler(const SamplingParams& params = SamplingParams());

    // Samples next token ID from logits [1, vocab_size]
    int32_t sample(const Tensor& logits);

private:
    SamplingParams params_;
};

} // namespace inference
} // namespace singularity
