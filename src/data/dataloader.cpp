#include "singularity/data/dataloader.h"
#include <iostream>
#include <cstring>

namespace singularity {
namespace data {

DataLoader::DataLoader(
    const std::string& binary_file_path,
    int batch_size,
    int seq_len,
    Device device
) : file_path_(binary_file_path), batch_size_(batch_size), seq_len_(seq_len), device_(device) {
    std::ifstream file(file_path_, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        throw std::runtime_error("[DataLoader Error] Failed to open dataset binary file at: '" + file_path_ + 
                                 "'. Please run 'python scripts/prepare_dataset.py' to generate tokenized binary data.");
    }

    std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);

    total_tokens_ = size / sizeof(uint16_t);
    if (total_tokens_ < static_cast<size_t>(batch_size_ * seq_len_ + 1)) {
        throw std::runtime_error("[DataLoader Error] Dataset size (" + std::to_string(total_tokens_) + 
                                 " tokens) is smaller than one batch (" + std::to_string(batch_size_ * seq_len_) + " tokens).");
    }

    std::vector<uint16_t> raw_tokens(total_tokens_);
    if (!file.read(reinterpret_cast<char*>(raw_tokens.data()), size)) {
        throw std::runtime_error("[DataLoader Error] Failed reading binary token stream from " + file_path_);
    }

    tokens_.resize(total_tokens_);
    for (size_t i = 0; i < total_tokens_; ++i) {
        tokens_[i] = static_cast<int32_t>(raw_tokens[i]);
    }
    std::cout << "[DataLoader] Memory-mapped " << total_tokens_ << " real tokens from " << file_path_ << "\n";
}

Batch DataLoader::next_batch() {
    Tensor inputs({batch_size_, seq_len_}, DType::INT32, Device::CPU);
    Tensor targets({batch_size_, seq_len_}, DType::INT32, Device::CPU);

    int32_t* in_ptr = inputs.data_ptr<int32_t>();
    int32_t* tgt_ptr = targets.data_ptr<int32_t>();

    std::uniform_int_distribution<size_t> dist(0, total_tokens_ - seq_len_ - 2);

    for (int b = 0; b < batch_size_; ++b) {
        size_t start_idx = dist(rng_);
        for (int s = 0; s < seq_len_; ++s) {
            in_ptr[b * seq_len_ + s] = tokens_[start_idx + s];
            tgt_ptr[b * seq_len_ + s] = tokens_[start_idx + s + 1]; // Next token prediction target
        }
    }

    Batch batch;
    batch.inputs = (device_ == Device::CUDA) ? inputs.to(Device::CUDA) : inputs;
    batch.targets = (device_ == Device::CUDA) ? targets.to(Device::CUDA) : targets;
    return batch;
}

} // namespace data
} // namespace singularity
