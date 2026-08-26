#include "singularity/nn/attention.h"
#include "singularity/kernels/elementwise.cuh"

namespace singularity {
namespace nn {

Attention::Attention(
    int hidden_size,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    float rope_theta,
    Device device
) : hidden_size_(hidden_size),
    num_heads_(num_heads),
    num_kv_heads_(num_kv_heads),
    head_dim_(head_dim),
    rope_theta_(rope_theta),
    wq_(hidden_size, num_heads * head_dim, device),
    wk_(hidden_size, num_kv_heads * head_dim, device),
    wv_(hidden_size, num_kv_heads * head_dim, device),
    wo_(num_heads * head_dim, hidden_size, device) {}

Tensor Attention::forward(const Tensor& input, int start_pos, bool is_causal) {
    int64_t B = input.size(0);
    int64_t S = input.size(1);

    // 1. Compute linear projections
    Tensor q = wq_.forward(input); // [B, S, num_heads * head_dim]
    Tensor k = wk_.forward(input); // [B, S, num_kv_heads * head_dim]
    Tensor v = wv_.forward(input); // [B, S, num_kv_heads * head_dim]

    // Reshape to 4D for multi-head attention
    Tensor q_4d = q.view({B, S, num_heads_, head_dim_});
    Tensor k_4d = k.view({B, S, num_kv_heads_, head_dim_});
    Tensor v_4d = v.view({B, S, num_kv_heads_, head_dim_});

    // 2. Apply RoPE to Q and K
    Tensor q_rope({B, S, num_heads_, head_dim_}, DType::FLOAT32, input.device());
    Tensor k_rope({B, S, num_kv_heads_, head_dim_}, DType::FLOAT32, input.device());

    kernels::rope_forward(q_4d, q_rope, start_pos, rope_theta_);
    kernels::rope_forward(k_4d, k_rope, start_pos, rope_theta_);

    // Save for backward pass
    saved_q_rope_ = q_rope;
    saved_k_rope_ = k_rope;
    saved_v_ = v_4d;

    // 3. Tiled FlashAttention forward
    Tensor attn_out({B, S, num_heads_, head_dim_}, DType::FLOAT32, input.device());
    Tensor lse({B, num_heads_, S}, DType::FLOAT32, input.device());

    kernels::flash_attention_forward(q_rope, k_rope, v_4d, attn_out, lse, is_causal);

    saved_attn_out_ = attn_out;
    saved_lse_ = lse;

    // 4. Output projection
    Tensor flat_attn = attn_out.view({B, S, num_heads_ * head_dim_});
    Tensor output = wo_.forward(flat_attn);

    return output;
}

Tensor Attention::backward(const Tensor& dOutput, int start_pos, bool is_causal) {
    int64_t B = dOutput.size(0);
    int64_t S = dOutput.size(1);

    // 1. Backward through Wo
    Tensor d_flat_attn = wo_.backward(dOutput);
    Tensor d_attn_out = d_flat_attn.view({B, S, num_heads_, head_dim_});

    // 2. Backward through FlashAttention
    Tensor dQ_rope({B, S, num_heads_, head_dim_}, DType::FLOAT32, dOutput.device());
    Tensor dK_rope({B, S, num_kv_heads_, head_dim_}, DType::FLOAT32, dOutput.device());
    Tensor dV({B, S, num_kv_heads_, head_dim_}, DType::FLOAT32, dOutput.device());

    kernels::flash_attention_backward(
        d_attn_out,
        saved_q_rope_, saved_k_rope_, saved_v_,
        saved_attn_out_, saved_lse_,
        dQ_rope, dK_rope, dV,
        is_causal
    );

    // 3. Backward through RoPE
    Tensor dQ({B, S, num_heads_, head_dim_}, DType::FLOAT32, dOutput.device());
    Tensor dK({B, S, num_kv_heads_, head_dim_}, DType::FLOAT32, dOutput.device());

    kernels::rope_backward(dQ_rope, dQ, start_pos, rope_theta_);
    kernels::rope_backward(dK_rope, dK, start_pos, rope_theta_);

    // 4. Backward through Wq, Wk, Wv projections
    Tensor dQ_flat = dQ.view({B, S, num_heads_ * head_dim_});
    Tensor dK_flat = dK.view({B, S, num_kv_heads_ * head_dim_});
    Tensor dV_flat = dV.view({B, S, num_kv_heads_ * head_dim_});

    Tensor dX_q = wq_.backward(dQ_flat);
    Tensor dX_k = wk_.backward(dK_flat);
    Tensor dX_v = wv_.backward(dV_flat);

    // 5. Fused GPU Accumulation: dInput = dX_q + dX_k + dX_v (CUDA kernel on GPU, OpenMP on CPU)
    Tensor dInput({B, S, hidden_size_}, DType::FLOAT32, dOutput.device());
    kernels::elementwise_add(dX_q, dX_k, dInput);
    kernels::elementwise_accumulate(dInput, dX_v);

    return dInput;
}

} // namespace nn
} // namespace singularity
