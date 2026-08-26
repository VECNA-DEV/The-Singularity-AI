#pragma once

#include <string>
#include <vector>
#include <unordered_map>
#include <map>
#include <cstdint>

namespace singularity {
namespace tokenizer {

class BPETokenizer {
public:
    BPETokenizer();

    // Loads vocabulary and BPE merges from files
    bool load(const std::string& vocab_path, const std::string& merges_path);

    // Encodes UTF-8 text into BPE token IDs using learned merge rules
    std::vector<int32_t> encode(const std::string& text, bool add_bos = true, bool add_eos = false) const;

    // Decodes BPE token IDs back into UTF-8 text
    std::string decode(const std::vector<int32_t>& tokens) const;

    size_t vocab_size() const { return vocab_size_; }
    int32_t pad_id() const { return pad_id_; }
    int32_t bos_id() const { return bos_id_; }
    int32_t eos_id() const { return eos_id_; }
    int32_t unk_id() const { return unk_id_; }

private:
    void build_default_vocab(size_t target_size);

    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<int32_t, std::string> id_to_token_;
    std::map<std::pair<int32_t, int32_t>, int32_t> bpe_merges_;
    std::map<std::pair<int32_t, int32_t>, int> bpe_ranks_;

    size_t vocab_size_ = 32000;
    int32_t pad_id_ = 0;
    int32_t bos_id_ = 1;
    int32_t eos_id_ = 2;
    int32_t unk_id_ = 3;
};

} // namespace tokenizer
} // namespace singularity
