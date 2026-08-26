#pragma once

#include "singularity/types.h"
#include "singularity/memory/tensor.h"
#include <string>

#if defined(USE_NCCL) && defined(__CUDACC__)
#include <nccl.h>
#else
typedef void* ncclComm_t;
#endif

namespace singularity {
namespace distributed {

class NCCLCommunicator {
public:
    static NCCLCommunicator& instance();

    // Initializes from environment variables RANK, WORLD_SIZE, LOCAL_RANK or parameters
    void init(int rank = -1, int world_size = -1);
    void finalize();

    int rank() const { return rank_; }
    int world_size() const { return world_size_; }
    bool is_distributed() const { return initialized_ && world_size_ > 1; }

    // Synchronizes and averages gradients across all GPUs in the cluster
    void all_reduce_gradients(Tensor& tensor);

    // Context Parallelism Ring Communication
    void send_recv_ring(const Tensor& send_tensor, Tensor& recv_tensor, int next_rank, int prev_rank);

    // Barrier synchronization across cluster
    void barrier();

private:
    NCCLCommunicator() = default;
    ~NCCLCommunicator();

    int rank_ = 0;
    int world_size_ = 1;
    int local_rank_ = 0;
    bool initialized_ = false;

    ncclComm_t comm_ = nullptr;
#ifdef __CUDACC__
    cudaStream_t stream_ = nullptr;
#else
    void* stream_ = nullptr;
#endif
};

} // namespace distributed
} // namespace singularity
