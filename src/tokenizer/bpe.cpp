#include "singularity/tokenizer/bpe.h"
#include <fstream>
#include <sstream>
#include <iostream>
#include <algorithm>
#include <regex>

namespace singularity {
namespace tokenizer {

BPETokenizer::BPETokenizer() {
    build_default_vocab(32000);
}

void BPETokenizer::build_default_vocab(size_t target_size) {
    token_to_id_.clear();
    id_to_token_.clear();
    bpe_merges_.clear();
    bpe_ranks_.clear();

    // Special tokens
    pad_id_ = 0; token_to_id_["<|pad|>"] = pad_id_; id_to_token_[pad_id_] = "<|pad|>";
    bos_id_ = 1; token_to_id_["<|begin_of_text|>"] = bos_id_; id_to_token_[bos_id_] = "<|begin_of_text|>";
    eos_id_ = 2; token_to_id_["<|end_of_text|>"] = eos_id_; id_to_token_[eos_id_] = "<|end_of_text|>";
    unk_id_ = 3; token_to_id_["<|unk|>"] = unk_id_; id_to_token_[unk_id_] = "<|unk|>";

    // 256 basic byte tokens
    for (int b = 0; b < 256; ++b) {
        std::string byte_str(1, static_cast<char>(b));
        int32_t id = 4 + b;
        token_to_id_[byte_str] = id;
        id_to_token_[id] = byte_str;
    }

    vocab_size_ = target_size;
}

bool BPETokenizer::load(const std::string& vocab_path, const std::string& merges_path) {
    std::ifstream v_file(vocab_path);
    std::ifstream m_file(merges_path);
    if (!v_file.is_open()) return false;

    token_to_id_.clear();
    id_to_token_.clear();
    bpe_merges_.clear();
    bpe_ranks_.clear();

    build_default_vocab(32000);

    // Read vocab.json directly if present
    std::string v_content((std::istreambuf_iterator<char>(v_file)), std::istreambuf_iterator<char>());
    size_t pos = 0;
    while ((pos = v_content.find('"', pos)) != std::string::npos) {
        size_t end_key = v_content.find('"', pos + 1);
        if (end_key == std::string::npos) break;
        std::string token = v_content.substr(pos + 1, end_key - pos - 1);
        size_t colon = v_content.find(':', end_key);
        if (colon != std::string::npos) {
            size_t val_start = v_content.find_first_of("0123456789", colon);
            if (val_start != std::string::npos && val_start < colon + 10) {
                size_t val_end = v_content.find_first_not_of("0123456789", val_start);
                int32_t id = std::stoi(v_content.substr(val_start, val_end - val_start));
                token_to_id_[token] = id;
                id_to_token_[id] = token;
                pos = val_end;
                continue;
            }
        }
        pos = end_key + 1;
    }

    // Read merges.txt (format: p0 p1 -> new_id)
    if (m_file.is_open()) {
        std::string line;
        int rank = 0;
        while (std::getline(m_file, line)) {
            if (line.empty()) continue;
            std::istringstream iss(line);
            int32_t p0, p1, new_id;
            std::string arrow;
            if (iss >> p0 >> p1 >> arrow >> new_id) {
                bpe_merges_[{p0, p1}] = new_id;
                bpe_ranks_[{p0, p1}] = rank++;
                if (id_to_token_.find(p0) != id_to_token_.end() && id_to_token_.find(p1) != id_to_token_.end()) {
                    std::string merged_str = id_to_token_[p0] + id_to_token_[p1];
                    token_to_id_[merged_str] = new_id;
                    id_to_token_[new_id] = merged_str;
                }
            }
        }
    }

    vocab_size_ = id_to_token_.size();
    return true;
}

std::vector<int32_t> BPETokenizer::encode(const std::string& text, bool add_bos, bool add_eos) const {
    std::vector<int32_t> tokens;
    if (add_bos) tokens.push_back(bos_id_);

    if (bpe_merges_.empty()) {
        // Fallback to byte tokens
        for (unsigned char c : text) {
            tokens.push_back(static_cast<int32_t>(c) + 4);
        }
    } else {
        // True BPE Greedy Merging Algorithm
        std::vector<int32_t> word_bytes;
        for (unsigned char c : text) {
            word_bytes.push_back(static_cast<int32_t>(c) + 4);
        }

        while (word_bytes.size() >= 2) {
            int min_rank = 1e9;
            std::pair<int32_t, int32_t> best_pair = {-1, -1};

            for (size_t i = 0; i < word_bytes.size() - 1; ++i) {
                auto it = bpe_ranks_.find({word_bytes[i], word_bytes[i + 1]});
                if (it != bpe_ranks_.end() && it->second < min_rank) {
                    min_rank = it->second;
                    best_pair = {word_bytes[i], word_bytes[i + 1]};
                }
            }

            if (best_pair.first == -1) break; // No more merges found

            int32_t new_id = bpe_merges_.at(best_pair);
            std::vector<int32_t> new_word;
            size_t i = 0;
            while (i < word_bytes.size()) {
                if (i < word_bytes.size() - 1 && word_bytes[i] == best_pair.first && word_bytes[i + 1] == best_pair.second) {
                    new_word.push_back(new_id);
                    i += 2;
                } else {
                    new_word.push_back(word_bytes[i]);
                    i += 1;
                }
            }
            word_bytes = new_word;
        }

        tokens.insert(tokens.end(), word_bytes.begin(), word_bytes.end());
    }

    if (add_eos) tokens.push_back(eos_id_);
    return tokens;
}

std::string BPETokenizer::decode(const std::vector<int32_t>& tokens) const {
    std::string result;
    for (int32_t id : tokens) {
        if (id == bos_id_ || id == eos_id_ || id == pad_id_) continue;

        auto it = id_to_token_.find(id);
        if (it != id_to_token_.end()) {
            result += it->second;
        } else if (id >= 4 && id < 260) {
            result += static_cast<char>(id - 4);
        }
    }
    return result;
}

} // namespace tokenizer
} // namespace singularity
