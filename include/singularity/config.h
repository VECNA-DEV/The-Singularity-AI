#pragma once

#include "singularity/types.h"
#include <string>
#include <fstream>
#include <sstream>
#include <iostream>

namespace singularity {

struct TrainingConfig {
    int micro_batch_size = 1;
    int gradient_accumulation_steps = 16;
    float learning_rate = 3e-4f;
    float min_learning_rate = 3e-5f;
    int warmup_steps = 2000;
    int max_steps = 100000;
    float weight_decay = 0.1f;
    float grad_clip = 1.0f;
    int context_parallel_size = 8;
};

struct ModelConfig {
    std::string model_type = "singularity-7b";
    int vocab_size = 32000;
    int hidden_size = 4096;
    int intermediate_size = 14336;
    int num_hidden_layers = 32;
    int num_attention_heads = 32;
    int num_key_value_heads = 8;
    int head_dim = 128;
    int max_position_embeddings = 131072; // 128k context window
    float rope_theta = 500000.0f;
    float rms_norm_eps = 1e-5f;
    bool tie_word_embeddings = false;
    DType dtype = DType::FLOAT32; // Default precision
    TrainingConfig training;

    // Helper: calculate total parameter count
    size_t count_parameters() const {
        size_t embed_params = (size_t)vocab_size * hidden_size;
        
        // Per layer:
        // Q: hidden * (heads * head_dim)
        size_t q_params = (size_t)hidden_size * (num_attention_heads * head_dim);
        // K: hidden * (kv_heads * head_dim)
        size_t k_params = (size_t)hidden_size * (num_key_value_heads * head_dim);
        // V: hidden * (kv_heads * head_dim)
        size_t v_params = (size_t)hidden_size * (num_key_value_heads * head_dim);
        // O: (heads * head_dim) * hidden
        size_t o_params = (size_t)(num_attention_heads * head_dim) * hidden_size;
        // SwiGLU: Gate, Up, Down
        size_t gate_params = (size_t)hidden_size * intermediate_size;
        size_t up_params = (size_t)hidden_size * intermediate_size;
        size_t down_params = (size_t)intermediate_size * hidden_size;
        // RMSNorms (input norm + post attn norm)
        size_t norm_params = (size_t)2 * hidden_size;

        size_t per_layer = q_params + k_params + v_params + o_params +
                           gate_params + up_params + down_params + norm_params;

        size_t all_layers = per_layer * num_hidden_layers;
        size_t final_norm = (size_t)hidden_size;
        size_t lm_head = tie_word_embeddings ? 0 : ((size_t)hidden_size * vocab_size);

        return embed_params + all_layers + final_norm + lm_head;
    }

    void print_summary() const {
        std::cout << "========================================================\n";
        std::cout << "  THE SINGULARITY AI - MODEL ARCHITECTURE CONFIGURATION \n";
        std::cout << "========================================================\n";
        std::cout << "  Model Type:             " << model_type << "\n";
        std::cout << "  Parameters:             " << (count_parameters() / 1e9) << " Billion (" << count_parameters() << ")\n";
        std::cout << "  Context Window:         " << max_position_embeddings << " tokens (128k)\n";
        std::cout << "  Hidden Size:            " << hidden_size << "\n";
        std::cout << "  Layers:                 " << num_hidden_layers << "\n";
        std::cout << "  Attention Heads (Q):    " << num_attention_heads << "\n";
        std::cout << "  KV Heads (GQA):         " << num_key_value_heads << " (Grouped-Query Attention 4:1)\n";
        std::cout << "  Head Dimension:         " << head_dim << "\n";
        std::cout << "  Intermediate (SwiGLU):  " << intermediate_size << "\n";
        std::cout << "  Vocabulary Size:        " << vocab_size << "\n";
        std::cout << "  RoPE Base Theta:        " << rope_theta << "\n";
        std::cout << "  RMSNorm Epsilon:        " << rms_norm_eps << "\n";
        std::cout << "  Precision:              " << dtype_to_string(dtype) << "\n";
        std::cout << "========================================================\n";
    }

    // Factory methods for presets
    static ModelConfig Singularity7B_128k() {
        ModelConfig cfg;
        cfg.model_type = "singularity-7b";
        cfg.vocab_size = 32000;
        cfg.hidden_size = 4096;
        cfg.intermediate_size = 14336;
        cfg.num_hidden_layers = 32;
        cfg.num_attention_heads = 32;
        cfg.num_key_value_heads = 8;
        cfg.head_dim = 128;
        cfg.max_position_embeddings = 131072;
        cfg.rope_theta = 500000.0f;
        cfg.rms_norm_eps = 1e-5f;
        cfg.tie_word_embeddings = false;
        return cfg;
    }

    static ModelConfig Micro125M() {
        ModelConfig cfg;
        cfg.model_type = "singularity-micro-125m";
        cfg.vocab_size = 32000;
        cfg.hidden_size = 768;
        cfg.intermediate_size = 2048;
        cfg.num_hidden_layers = 12;
        cfg.num_attention_heads = 12;
        cfg.num_key_value_heads = 4;
        cfg.head_dim = 64;
        cfg.max_position_embeddings = 4096;
        cfg.rope_theta = 10000.0f;
        cfg.rms_norm_eps = 1e-5f;
        cfg.tie_word_embeddings = false;
        return cfg;
    }
};

} // namespace singularity
