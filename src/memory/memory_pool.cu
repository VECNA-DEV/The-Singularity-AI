#include "singularity/memory/memory_pool.h"
#include <iostream>
#include <algorithm>

namespace singularity {

MemoryPool& MemoryPool::instance() {
    static MemoryPool pool;
    return pool;
}

MemoryPool::MemoryPool() : total_allocated_gpu_(0), total_allocated_cpu_(0), total_cached_gpu_(0), total_cached_cpu_(0) {}

MemoryPool::~MemoryPool() {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& blk : blocks_) {
        if (blk.ptr) {
            if (blk.device == Device::CUDA) {
#ifdef __CUDACC__
                cudaFree(blk.ptr);
#else
                std::free(blk.ptr);
#endif
            } else {
                std::free(blk.ptr);
            }
        }
    }
    blocks_.clear();
    ptr_to_block_idx_.clear();
}

void* MemoryPool::allocate(size_t bytes, Device device) {
    std::lock_guard<std::mutex> lock(mutex_);
    size_t aligned_bytes = align_size(bytes);

    // 1. Search for a reusable free block in the caching arena
    for (size_t i = 0; i < blocks_.size(); ++i) {
        if (!blocks_[i].in_use && blocks_[i].device == device && blocks_[i].size >= aligned_bytes && blocks_[i].ptr) {
            blocks_[i].in_use = true;
            if (device == Device::CUDA) total_allocated_gpu_ += blocks_[i].size;
            else total_allocated_cpu_ += blocks_[i].size;
            return blocks_[i].ptr;
        }
    }

    // 2. Allocate fresh aligned memory from device driver
    void* raw_ptr = nullptr;
    if (device == Device::CUDA) {
#ifdef __CUDACC__
        cudaError_t err = cudaMalloc(&raw_ptr, aligned_bytes);
        if (err != cudaSuccess) {
            // Out of memory: purge unused cached blocks and rebuild index map
            for (auto& blk : blocks_) {
                if (!blk.in_use && blk.device == Device::CUDA && blk.ptr) {
                    cudaFree(blk.ptr);
                    total_cached_gpu_ -= blk.size;
                    ptr_to_block_idx_.erase(blk.ptr);
                    blk.ptr = nullptr;
                    blk.size = 0;
                }
            }
            CUDA_CHECK(cudaMalloc(&raw_ptr, aligned_bytes));
        }
        total_allocated_gpu_ += aligned_bytes;
        total_cached_gpu_ += aligned_bytes;
#else
        raw_ptr = std::malloc(aligned_bytes);
        total_allocated_gpu_ += aligned_bytes;
        total_cached_gpu_ += aligned_bytes;
#endif
    } else {
        raw_ptr = std::malloc(aligned_bytes);
        total_allocated_cpu_ += aligned_bytes;
        total_cached_cpu_ += aligned_bytes;
    }

    Block blk;
    blk.ptr = raw_ptr;
    blk.size = aligned_bytes;
    blk.in_use = true;
    blk.device = device;

    size_t idx = blocks_.size();
    blocks_.push_back(blk);
    ptr_to_block_idx_[raw_ptr] = idx;

    return raw_ptr;
}

void MemoryPool::free(void* ptr, Device device) {
    if (!ptr) return;

    std::lock_guard<std::mutex> lock(mutex_);
    auto it = ptr_to_block_idx_.find(ptr);
    if (it != ptr_to_block_idx_.end()) {
        size_t idx = it->second;
        blocks_[idx].in_use = false;
        if (device == Device::CUDA) {
            total_allocated_gpu_ -= blocks_[idx].size;
        } else {
            total_allocated_cpu_ -= blocks_[idx].size;
        }
    }
}

void MemoryPool::empty_cache() {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<Block> active_blocks;
    std::unordered_map<void*, size_t> new_map;

    for (auto& blk : blocks_) {
        if (!blk.in_use && blk.ptr) {
            if (blk.device == Device::CUDA) {
#ifdef __CUDACC__
                cudaFree(blk.ptr);
                total_cached_gpu_ -= blk.size;
#else
                std::free(blk.ptr);
#endif
            } else {
                std::free(blk.ptr);
                total_cached_cpu_ -= blk.size;
            }
        } else if (blk.in_use && blk.ptr) {
            size_t new_idx = active_blocks.size();
            active_blocks.push_back(blk);
            new_map[blk.ptr] = new_idx;
        }
    }

    blocks_ = std::move(active_blocks);
    ptr_to_block_idx_ = std::move(new_map);
}

size_t MemoryPool::get_allocated_bytes(Device device) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return (device == Device::CUDA) ? total_allocated_gpu_ : total_allocated_cpu_;
}

size_t MemoryPool::get_cached_bytes(Device device) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return (device == Device::CUDA) ? total_cached_gpu_ : total_cached_cpu_;
}

void MemoryPool::print_memory_stats() const {
    std::cout << "[MemoryPool Status]\n"
              << "  GPU Active Allocated: " << (total_allocated_gpu_ / (1024 * 1024)) << " MB\n"
              << "  GPU Cache Footprint:  " << (total_cached_gpu_ / (1024 * 1024)) << " MB\n"
              << "  CPU Active Allocated: " << (total_allocated_cpu_ / (1024 * 1024)) << " MB\n"
              << "  CPU Cache Footprint:  " << (total_cached_cpu_ / (1024 * 1024)) << " MB\n";
}

} // namespace singularity
