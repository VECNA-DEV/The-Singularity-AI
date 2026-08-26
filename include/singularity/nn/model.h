#pragma once

#include "singularity/config.h"
#include "singularity/nn/module.h"
#include "singularity/nn/transformer_block.h"
#include "singularity/nn/linear.h"
#include "singularity/kernels/rmsnorm.cuh"
#include "singularity/kernels/cross_entropy.cuh"
#include "singularity/distributed/nccl_comm.h"
#include <memory>
#include <vector>
#include <string>

namespace singularity {
namespace nn {

class SingularityModel : public Module {
public:
    SingularityModel(const ModelConfig& config, Device device = Device::CUDA);

    // Forward pass returning raw logits
    Tensor forward(const Tensor& input_ids, int start_pos = 0, bool is_causal = true);

    // Forward pass returning scalar loss directly
    float forward_loss(const Tensor& input_ids, const Tensor& targets, int start_pos = 0);

    // Full backpropagation pass from loss to parameters
    void backward();

    // Checkpoint management
    bool save_checkpoint(const std::string& file_path) const;
    bool load_checkpoint(const std::string& file_path);

    std::vector<Parameter*> parameters() override;

    const ModelConfig& config() const { return config_; }
    Device device() const { return device_; }

private:
    void embedding_forward(const Tensor& input_ids, Tensor& embed_out);
    void embedding_backward(const Tensor& dEmbed_out, const Tensor& input_ids);

    ModelConfig config_;
    Device device_;

    Parameter tok_embeddings_;
    std::vector<std::unique_ptr<TransformerBlock>> layers_;
    Parameter final_norm_gamma_;
    std::unique_ptr<Linear> lm_head_;

    // Execution state cached for backward pass
    Tensor saved_input_ids_;
    Tensor saved_embed_out_;
    std::vector<Tensor> saved_layer_outputs_;
    Tensor saved_final_normed_;
    Tensor saved_final_rstd_;
    Tensor saved_logits_;
    Tensor d_logits_;
};

} // namespace nn
} // namespace singularity
