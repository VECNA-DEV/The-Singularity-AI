#include "singularity/inference/sampler.h"
#include <vector>
#include <algorithm>
#include <numeric>
#include <random>
#include <cmath>

namespace singularity {
namespace inference {

Sampler::Sampler(const SamplingParams& params) : params_(params) {}

int32_t Sampler::sample(const Tensor& logits) {
    Tensor host_logits = logits.to(Device::CPU);
    const float* ptr = host_logits.data_ptr<float>();
    int64_t vocab_size = host_logits.numel();

    // 1. Apply temperature
    std::vector<std::pair<float, int32_t>> scored_tokens;
    scored_tokens.reserve(vocab_size);

    float temp = std::max(1e-4f, params_.temperature);

    for (int32_t i = 0; i < vocab_size; ++i) {
        scored_tokens.push_back({ptr[i] / temp, i});
    }

    // 2. Sort descending
    std::sort(scored_tokens.begin(), scored_tokens.end(), [](const auto& a, const auto& b) {
        return a.first > b.first;
    });

    // 3. Top-K truncation
    int k = std::min<int>(params_.top_k, static_cast<int>(vocab_size));
    if (k <= 0) k = static_cast<int>(vocab_size);

    // Compute softmax on top-K
    float max_val = scored_tokens[0].first;
    float sum_exp = 0.0f;
    std::vector<float> probs(k);

    for (int i = 0; i < k; ++i) {
        probs[i] = std::exp(scored_tokens[i].first - max_val);
        sum_exp += probs[i];
    }

    for (int i = 0; i < k; ++i) {
        probs[i] /= sum_exp;
    }

    // 4. Top-P (Nucleus) truncation
    float cum_prob = 0.0f;
    int p_cutoff = k;
    for (int i = 0; i < k; ++i) {
        cum_prob += probs[i];
        if (cum_prob >= params_.top_p) {
            p_cutoff = i + 1;
            break;
        }
    }

    // Renormalize top-P probs
    float p_sum = 0.0f;
    for (int i = 0; i < p_cutoff; ++i) p_sum += probs[i];
    for (int i = 0; i < p_cutoff; ++i) probs[i] /= p_sum;

    // 5. Multinomial sample
    static std::mt19937 gen(1337);
    std::uniform_real_distribution<float> dis(0.0f, 1.0f);
    float r = dis(gen);

    float running = 0.0f;
    for (int i = 0; i < p_cutoff; ++i) {
        running += probs[i];
        if (r <= running) {
            return scored_tokens[i].second;
        }
    }

    return scored_tokens[0].second;
}

} // namespace inference
} // namespace singularity
