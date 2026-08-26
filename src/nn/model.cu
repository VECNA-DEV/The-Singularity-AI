#include "singularity/nn/model.h"
#include <fstream>
#include <iostream>
#include <cmath>

namespace singularity {
namespace nn {

#ifdef __CUDACC__
__global__ void embedding_forward_kernel(
    const int32_t* __restrict__ input_ids,
    const float* __restrict__ table,
    float* __restrict__ output,
    int64_t total_tokens,
    int hidden_size,
    int vocab_size
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total_elements = total_tokens * hidden_size;
    if (idx >= total_elements) return;

    int64_t token_idx = idx / hidden_size;
    int dim = idx % hidden_size;

    int32_t token_id = input_ids[token_idx];
    if (token_id >= 0 && token_id < vocab_size) {
        output[idx] = table[token_id * hidden_size + dim];
    } else {
        output[idx] = 0.0f;
    }
}

__global__ void embedding_backward_kernel(
    const float* __restrict__ dOutput,
    const int32_t* __restrict__ input_ids,
    float* __restrict__ dTable,
    int64_t total_tokens,
    int hidden_size,
    int vocab_size
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total_elements = total_tokens * hidden_size;
    if (idx >= total_elements) return;

    int64_t token_idx = idx / hidden_size;
    int dim = idx % hidden_size;

    int32_t token_id = input_ids[token_idx];
    if (token_id >= 0 && token_id < vocab_size) {
        atomicAdd(&dTable[token_id * hidden_size + dim], dOutput[idx]);
    }
}
#endif

SingularityModel::SingularityModel(const ModelConfig& config, Device device)
    : config_(config), device_(device) {
    
    // 1. Token Embeddings: [vocab_size, hidden_size]
    tok_embeddings_.name = "tok_embeddings.weight";
    float embed_std = 1.0f / std::sqrt((float)config.hidden_size);
    tok_embeddings_.tensor = Tensor::randn({config.vocab_size, config.hidden_size}, 0.0f, embed_std, DType::FLOAT32, device, true);

    // 2. Transformer Decoder Layers
    layers_.reserve(config.num_hidden_layers);
    for (int i = 0; i < config.num_hidden_layers; ++i) {
        layers_.push_back(std::make_unique<TransformerBlock>(
            i,
            config.hidden_size,
            config.intermediate_size,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
            config.rope_theta,
            config.rms_norm_eps,
            device
        ));
    }

    // 3. Final RMSNorm
    final_norm_gamma_.name = "norm.weight";
    final_norm_gamma_.tensor = Tensor::ones({config.hidden_size}, DType::FLOAT32, device, true);

    // 4. Output LM Head (Un-tied or Tied)
    if (!config.tie_word_embeddings) {
        lm_head_ = std::make_unique<Linear>(config.hidden_size, config.vocab_size, device);
        lm_head_->set_name("lm_head.weight");
    }
}

std::vector<Parameter*> SingularityModel::parameters() {
    std::vector<Parameter*> params = { &tok_embeddings_, &final_norm_gamma_ };
    for (auto& layer : layers_) {
        for (auto* p : layer->parameters()) {
            params.push_back(p);
        }
    }
    if (lm_head_) {
        for (auto* p : lm_head_->parameters()) {
            params.push_back(p);
        }
    }
    return params;
}

void SingularityModel::embedding_forward(const Tensor& input_ids, Tensor& embed_out) {
    int64_t B = input_ids.size(0);
    int64_t S = input_ids.size(1);
    int64_t total_tokens = B * S;
    int hidden_size = config_.hidden_size;

    if (device_ == Device::CUDA) {
#ifdef __CUDACC__
        int64_t total_elements = total_tokens * hidden_size;
        int threads = 256;
        int blocks = (int)((total_elements + threads - 1) / threads);

        embedding_forward_kernel<<<blocks, threads>>>(
            input_ids.data_ptr<int32_t>(),
            tok_embeddings_.tensor.data_ptr<float>(),
            embed_out.data_ptr<float>(),
            total_tokens,
            hidden_size,
            config_.vocab_size
        );
        CUDA_CHECK(cudaGetLastError());
#endif
    } else {
        const int32_t* ids = input_ids.data_ptr<int32_t>();
        const float* table = tok_embeddings_.tensor.data_ptr<float>();
        float* out = embed_out.data_ptr<float>();

        #pragma omp parallel for collapse(2)
        for (int64_t t = 0; t < total_tokens; ++t) {
            for (int d = 0; d < hidden_size; ++d) {
                int32_t id = ids[t];
                out[t * hidden_size + d] = (id >= 0 && id < config_.vocab_size) ? table[id * hidden_size + d] : 0.0f;
            }
        }
    }
}

void SingularityModel::embedding_backward(const Tensor& dEmbed_out, const Tensor& input_ids) {
    int64_t total_tokens = input_ids.numel();
    int hidden_size = config_.hidden_size;

    if (device_ == Device::CUDA) {
#ifdef __CUDACC__
        int64_t total_elements = total_tokens * hidden_size;
        int threads = 256;
        int blocks = (int)((total_elements + threads - 1) / threads);

        embedding_backward_kernel<<<blocks, threads>>>(
            dEmbed_out.data_ptr<float>(),
            input_ids.data_ptr<int32_t>(),
            tok_embeddings_.tensor.grad_ptr<float>(),
            total_tokens,
            hidden_size,
            config_.vocab_size
        );
        CUDA_CHECK(cudaGetLastError());
#endif
    } else {
        const float* dout = dEmbed_out.data_ptr<float>();
        const int32_t* ids = input_ids.data_ptr<int32_t>();
        float* dtable = tok_embeddings_.tensor.grad_ptr<float>();

        for (int64_t t = 0; t < total_tokens; ++t) {
            int32_t id = ids[t];
            if (id >= 0 && id < config_.vocab_size) {
                for (int d = 0; d < hidden_size; ++d) {
                    dtable[id * hidden_size + d] += dout[t * hidden_size + d];
                }
            }
        }
    }
}

Tensor SingularityModel::forward(const Tensor& input_ids, int start_pos, bool is_causal) {
    saved_input_ids_ = input_ids;
    int64_t B = input_ids.size(0);
    int64_t S = input_ids.size(1);

    // 1. Embedding lookup
    Tensor h({B, S, config_.hidden_size}, DType::FLOAT32, device_);
    embedding_forward(input_ids, h);
    saved_embed_out_ = h;

    saved_layer_outputs_.clear();
    saved_layer_outputs_.reserve(config_.num_hidden_layers);

    // 2. Transformer layers
    for (size_t i = 0; i < layers_.size(); ++i) {
        h = layers_[i]->forward(h, start_pos, is_causal);
        saved_layer_outputs_.push_back(h);
    }

    // 3. Final RMSNorm
    Tensor normed({B, S, config_.hidden_size}, DType::FLOAT32, device_);
    Tensor rstd({B, S}, DType::FLOAT32, device_);
    kernels::rmsnorm_forward(h, final_norm_gamma_.tensor, normed, rstd, config_.rms_norm_eps);

    saved_final_normed_ = normed;
    saved_final_rstd_ = rstd;

    // 4. LM Head projection
    Tensor logits({B, S, config_.vocab_size}, DType::FLOAT32, device_);
    if (lm_head_) {
        logits = lm_head_->forward(normed);
    } else {
        // Tied embeddings projection: logits = normed @ tok_embeddings^T
        Tensor flat_normed = normed.view({B * S, config_.hidden_size});
        Tensor flat_logits = logits.view({B * S, config_.vocab_size});
        kernels::gemm_forward(flat_normed, tok_embeddings_.tensor, flat_logits, false, true, 1.0f, 0.0f);
    }

    saved_logits_ = logits;
    return logits;
}

float SingularityModel::forward_loss(const Tensor& input_ids, const Tensor& targets, int start_pos) {
    Tensor logits = forward(input_ids, start_pos, true);

    int64_t B = input_ids.size(0);
    int64_t S = input_ids.size(1);
    int64_t total_tokens = B * S;

    Tensor flat_logits = logits.view({total_tokens, config_.vocab_size});
    Tensor flat_targets = targets.view({total_tokens});

    d_logits_ = Tensor({total_tokens, config_.vocab_size}, DType::FLOAT32, device_);

    // Fused Cross-Entropy loss and gradient calculation
    float loss = kernels::cross_entropy_forward_backward(flat_logits, flat_targets, d_logits_);
    return loss;
}

void SingularityModel::backward() {
    int64_t B = saved_input_ids_.size(0);
    int64_t S = saved_input_ids_.size(1);

    // 1. Backward through LM Head (Handling both Tied Embeddings and Dedicated LM Head)
    Tensor d_final_normed({B, S, config_.hidden_size}, DType::FLOAT32, device_);
    if (lm_head_) {
        Tensor d_logits_3d = d_logits_.view({B, S, config_.vocab_size});
        d_final_normed = lm_head_->backward(d_logits_3d);
    } else {
        // Tied embeddings backward:
        // 1. d_final_normed = d_logits @ tok_embeddings
        Tensor flat_normed = saved_final_normed_.view({B * S, config_.hidden_size});
        Tensor flat_d_normed = d_final_normed.view({B * S, config_.hidden_size});
        kernels::gemm_forward(d_logits_, tok_embeddings_.tensor, flat_d_normed, false, false, 1.0f, 0.0f);

        // 2. d_tok_embeddings += d_logits^T @ flat_normed
        Tensor d_embed = tok_embeddings_.tensor.grad_view();
        kernels::gemm_forward(d_logits_, flat_normed, d_embed, true, false, 1.0f, 1.0f);
    }

    // 2. Backward through Final RMSNorm
    Tensor d_h({B, S, config_.hidden_size}, DType::FLOAT32, device_);
    Tensor last_hidden = saved_layer_outputs_.back();
    Tensor d_gamma = final_norm_gamma_.tensor.grad_view();
    kernels::rmsnorm_backward(
        d_final_normed,
        last_hidden,
        final_norm_gamma_.tensor,
        saved_final_rstd_,
        d_h,
        d_gamma
    );

    // 3. Backward through 32 Transformer layers in reverse order
    for (int i = static_cast<int>(layers_.size()) - 1; i >= 0; --i) {
        d_h = layers_[i]->backward(d_h, 0, true);
    }

    // 4. Backward through Token Embedding table
    embedding_backward(d_h, saved_input_ids_);

    // 5. Distributed Gradient All-Reduce Synchronization across GPU cluster
    if (distributed::NCCLCommunicator::instance().is_distributed()) {
        for (auto* p : parameters()) {
            distributed::NCCLCommunicator::instance().all_reduce_gradients(p->tensor);
        }
    }
}

bool SingularityModel::save_checkpoint(const std::string& file_path) const {
    std::ofstream out(file_path, std::ios::binary);
    if (!out.is_open()) return false;

    // Header magic
    uint32_t magic = 0x53494E47; // 'SING'
    out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));

    auto params = const_cast<SingularityModel*>(this)->parameters();
    uint32_t num_params = static_cast<uint32_t>(params.size());
    out.write(reinterpret_cast<const char*>(&num_params), sizeof(num_params));

    for (auto* p : params) {
        Tensor host_t = p->tensor.to(Device::CPU);
        uint32_t name_len = static_cast<uint32_t>(p->name.size());
        out.write(reinterpret_cast<const char*>(&name_len), sizeof(name_len));
        out.write(p->name.data(), name_len);

        size_t nbytes = host_t.nbytes();
        out.write(reinterpret_cast<const char*>(&nbytes), sizeof(nbytes));
        out.write(reinterpret_cast<const char*>(host_t.raw_data()), nbytes);
    }

    std::cout << "[Checkpoint] Successfully saved model to " << file_path << "\n";
    return true;
}

bool SingularityModel::load_checkpoint(const std::string& file_path) {
    std::ifstream in(file_path, std::ios::binary);
    if (!in.is_open()) return false;

    uint32_t magic = 0;
    in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    if (magic != 0x53494E47) return false;

    uint32_t num_params = 0;
    in.read(reinterpret_cast<char*>(&num_params), sizeof(num_params));

    auto params = parameters();
    for (uint32_t i = 0; i < num_params; ++i) {
        uint32_t name_len = 0;
        in.read(reinterpret_cast<char*>(&name_len), sizeof(name_len));
        std::string name(name_len, ' ');
        in.read(&name[0], name_len);

        size_t nbytes = 0;
        in.read(reinterpret_cast<char*>(&nbytes), sizeof(nbytes));
        std::vector<char> buffer(nbytes);
        in.read(buffer.data(), nbytes);

        for (auto* p : params) {
            if (p->name == name) {
                p->tensor.copy_from_host(buffer.data(), nbytes);
                break;
            }
        }
    }

    std::cout << "[Checkpoint] Successfully loaded model from " << file_path << "\n";
    return true;
}

} // namespace nn
} // namespace singularity
