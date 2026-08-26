#pragma once

#include "singularity/types.h"
#include "singularity/memory/tensor.h"
#include <string>
#include <vector>
#include <fstream>
#include <random>

namespace singularity {
namespace data {

struct Batch {
    Tensor inputs;  // [B, S] (INT32)
    Tensor targets; // [B, S] (INT32) shifted by +1 token
};

class DataLoader {
public:
    DataLoader(
        const std::string& binary_file_path,
        int batch_size,
        int seq_len,
        Device device = Device::CUDA
    );

    // Get next batch of training data
    Batch next_batch();

    size_t total_tokens() const { return total_tokens_; }
    int batch_size() const { return batch_size_; }
    int seq_len() const { return seq_len_; }

private:
    std::string file_path_;
    int batch_size_;
    int seq_len_;
    Device device_;

    std::vector<int32_t> tokens_;
    size_t total_tokens_ = 0;
    size_t current_token_idx_ = 0;
    std::mt19937 rng_{42};
};

} // namespace data
} // namespace singularity
