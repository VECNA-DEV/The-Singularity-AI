#pragma once

#include "singularity/types.h"
#include "singularity/memory/tensor.h"

namespace singularity {
namespace kernels {

// FlashAttention Forward (Tiled SRAM Online Softmax) with GQA and Causal Masking
// Supports sequences up to 131,072 tokens (128k)
void flash_attention_forward(
    const Tensor& Q,        // [B, S, num_heads_q, head_dim]
    const Tensor& K,        // [B, S, num_heads_kv, head_dim]
    const Tensor& V,        // [B, S, num_heads_kv, head_dim]
    Tensor& Out,            // [B, S, num_heads_q, head_dim]
    Tensor& LSE,            // [B, num_heads_q, S] (LogSumExp stats for backward)
    bool is_causal = true,
    float softmax_scale = 0.0f
);

// FlashAttention Backward (Tiled SRAM gradient reconstruction)
void flash_attention_backward(
    const Tensor& dOut,     // [B, S, num_heads_q, head_dim]
    const Tensor& Q,        // [B, S, num_heads_q, head_dim]
    const Tensor& K,        // [B, S, num_heads_kv, head_dim]
    const Tensor& V,        // [B, S, num_heads_kv, head_dim]
    const Tensor& Out,      // [B, S, num_heads_q, head_dim]
    const Tensor& LSE,      // [B, num_heads_q, S]
    Tensor& dQ,             // [B, S, num_heads_q, head_dim]
    Tensor& dK,             // [B, S, num_heads_kv, head_dim]
    Tensor& dV,             // [B, S, num_heads_kv, head_dim]
    bool is_causal = true,
    float softmax_scale = 0.0f
);

} // namespace kernels
} // namespace singularity
