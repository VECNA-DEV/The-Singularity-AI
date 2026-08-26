#pragma once

#include "singularity/types.h"
#include "singularity/memory/tensor.h"
#include <vector>

namespace singularity {
namespace inference {

class KVCache {
public:
    KVCache(
        int num_layers,
        int max_batch_size,
        int max_seq_len,
        int num_kv_heads,
        int head_dim,
        Device device = Device::CUDA
    );

    // Update KV cache with new token at position `pos`
    void update(int layer_idx, int pos, const Tensor& k_new, const Tensor& v_new);

    // Get views of K and V up to sequence length `current_len`
    Tensor get_k(int layer_idx, int current_len) const;
    Tensor get_v(int layer_idx, int current_len) const;

    void reset();

private:
    int num_layers_;
    int max_batch_size_;
    int max_seq_len_;
    int num_kv_heads_;
    int head_dim_;
    Device device_;

    std::vector<Tensor> k_cache_; // [num_layers, max_batch_size, max_seq_len, num_kv_heads, head_dim]
    std::vector<Tensor> v_cache_;
};

} // namespace inference
} // namespace singularity
