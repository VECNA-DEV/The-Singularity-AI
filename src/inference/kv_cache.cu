#include "singularity/inference/kv_cache.h"
#include <cstring>

namespace singularity {
namespace inference {

KVCache::KVCache(
    int num_layers,
    int max_batch_size,
    int max_seq_len,
    int num_kv_heads,
    int head_dim,
    Device device
) : num_layers_(num_layers),
    max_batch_size_(max_batch_size),
    max_seq_len_(max_seq_len),
    num_kv_heads_(num_kv_heads),
    head_dim_(head_dim),
    device_(device) {
    
    k_cache_.reserve(num_layers);
    v_cache_.reserve(num_layers);

    for (int i = 0; i < num_layers; ++i) {
        k_cache_.push_back(Tensor::zeros({max_batch_size, max_seq_len, num_kv_heads, head_dim}, DType::FLOAT32, device));
        v_cache_.push_back(Tensor::zeros({max_batch_size, max_seq_len, num_kv_heads, head_dim}, DType::FLOAT32, device));
    }
}

void KVCache::update(int layer_idx, int pos, const Tensor& k_new, const Tensor& v_new) {
    int B = static_cast<int>(k_new.size(0));
    int S = static_cast<int>(k_new.size(1));
    int stride_pos = num_kv_heads_ * head_dim_;

    if (device_ == Device::CUDA) {
#ifdef __CUDACC__
        for (int b = 0; b < B; ++b) {
            float* k_dst = k_cache_[layer_idx].data_ptr<float>() + ((b * max_seq_len_ + pos) * stride_pos);
            float* v_dst = v_cache_[layer_idx].data_ptr<float>() + ((b * max_seq_len_ + pos) * stride_pos);

            const float* k_src = k_new.data_ptr<float>() + (b * S * stride_pos);
            const float* v_src = v_new.data_ptr<float>() + (b * S * stride_pos);

            size_t bytes = S * stride_pos * sizeof(float);
            CUDA_CHECK(cudaMemcpy(k_dst, k_src, bytes, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(v_dst, v_src, bytes, cudaMemcpyDeviceToDevice));
        }
#endif
    } else {
        for (int b = 0; b < B; ++b) {
            float* k_dst = k_cache_[layer_idx].data_ptr<float>() + ((b * max_seq_len_ + pos) * stride_pos);
            float* v_dst = v_cache_[layer_idx].data_ptr<float>() + ((b * max_seq_len_ + pos) * stride_pos);

            const float* k_src = k_new.data_ptr<float>() + (b * S * stride_pos);
            const float* v_src = v_new.data_ptr<float>() + (b * S * stride_pos);

            size_t bytes = S * stride_pos * sizeof(float);
            std::memcpy(k_dst, k_src, bytes);
            std::memcpy(v_dst, v_src, bytes);
        }
    }
}

Tensor KVCache::get_k(int layer_idx, int current_len) const {
    Tensor k_slice({max_batch_size_, current_len, num_kv_heads_, head_dim_}, DType::FLOAT32, device_);
    int stride_pos = num_kv_heads_ * head_dim_;
    size_t copy_bytes = current_len * stride_pos * sizeof(float);

    for (int b = 0; b < max_batch_size_; ++b) {
        const float* src = k_cache_[layer_idx].data_ptr<float>() + (b * max_seq_len_ * stride_pos);
        float* dst = k_slice.data_ptr<float>() + (b * current_len * stride_pos);
        if (device_ == Device::CUDA) {
#ifdef __CUDACC__
            CUDA_CHECK(cudaMemcpy(dst, src, copy_bytes, cudaMemcpyDeviceToDevice));
#endif
        } else {
            std::memcpy(dst, src, copy_bytes);
        }
    }
    return k_slice;
}

Tensor KVCache::get_v(int layer_idx, int current_len) const {
    Tensor v_slice({max_batch_size_, current_len, num_kv_heads_, head_dim_}, DType::FLOAT32, device_);
    int stride_pos = num_kv_heads_ * head_dim_;
    size_t copy_bytes = current_len * stride_pos * sizeof(float);

    for (int b = 0; b < max_batch_size_; ++b) {
        const float* src = v_cache_[layer_idx].data_ptr<float>() + (b * max_seq_len_ * stride_pos);
        float* dst = v_slice.data_ptr<float>() + (b * current_len * stride_pos);
        if (device_ == Device::CUDA) {
#ifdef __CUDACC__
            CUDA_CHECK(cudaMemcpy(dst, src, copy_bytes, cudaMemcpyDeviceToDevice));
#endif
        } else {
            std::memcpy(dst, src, copy_bytes);
        }
    }
    return v_slice;
}

void KVCache::reset() {
    for (int i = 0; i < num_layers_; ++i) {
        k_cache_[i].fill_(0.0f);
        v_cache_[i].fill_(0.0f);
    }
}

} // namespace inference
} // namespace singularity
