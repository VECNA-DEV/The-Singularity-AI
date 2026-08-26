#pragma once

#include "singularity/types.h"
#include <unordered_map>
#include <vector>
#include <mutex>
#include <cstddef>

namespace singularity {

static inline size_t align_size(size_t bytes, size_t alignment = 256) {
    return (bytes + alignment - 1) & ~(alignment - 1);
}

class MemoryPool {
public:
    static MemoryPool& instance();

    // Allocate memory on specified device
    void* allocate(size_t bytes, Device device = Device::CUDA);

    // Free memory (returns to pool for reuse)
    void free(void* ptr, Device device = Device::CUDA);

    // Release all pooled memory back to the OS/GPU driver
    void empty_cache();

    // Diagnostics
    size_t get_allocated_bytes(Device device = Device::CUDA) const;
    size_t get_cached_bytes(Device device = Device::CUDA) const;
    void print_memory_stats() const;

private:
    MemoryPool();
    ~MemoryPool();

    MemoryPool(const MemoryPool&) = delete;
    MemoryPool& operator=(const MemoryPool&) = delete;

    struct Block {
        void* ptr = nullptr;
        size_t size = 0;
        bool in_use = false;
        Device device = Device::CUDA;
    };

    mutable std::mutex mutex_;
    std::vector<Block> blocks_;
    std::unordered_map<void*, size_t> ptr_to_block_idx_;

    size_t total_allocated_gpu_ = 0;
    size_t total_cached_gpu_ = 0;
    size_t total_allocated_cpu_ = 0;
    size_t total_cached_cpu_ = 0;
};

} // namespace singularity
