#include "singularity/distributed/nccl_comm.h"
#include "singularity/kernels/elementwise.cuh"
#include <iostream>
#include <fstream>
#include <thread>
#include <chrono>
#include <cstdlib>
#include <cstdio>

namespace singularity {
namespace distributed {

NCCLCommunicator& NCCLCommunicator::instance() {
    static NCCLCommunicator comm;
    return comm;
}

NCCLCommunicator::~NCCLCommunicator() {
    finalize();
}

void NCCLCommunicator::init(int rank, int world_size) {
    if (initialized_) return;

    const char* env_rank = std::getenv("RANK");
    const char* env_world_size = std::getenv("WORLD_SIZE");
    const char* env_local_rank = std::getenv("LOCAL_RANK");

    if (rank >= 0) {
        rank_ = rank;
    } else if (env_rank) {
        rank_ = std::atoi(env_rank);
    } else {
        rank_ = 0;
    }

    if (world_size >= 0) {
        world_size_ = world_size;
    } else if (env_world_size) {
        world_size_ = std::atoi(env_world_size);
    } else {
        world_size_ = 1;
    }

    if (env_local_rank) {
        local_rank_ = std::atoi(env_local_rank);
    } else {
        local_rank_ = (rank_ >= 0) ? (rank_ % 8) : 0;
    }

#if defined(USE_NCCL) || defined(__CUDACC__)
    if (world_size_ > 1) {
        // Robust multi-GPU device assignment
        int device_count = 0;
        cudaGetDeviceCount(&device_count);
        int target_dev = (device_count == 1) ? 0 : local_rank_;
        CUDA_CHECK(cudaSetDevice(target_dev));
        CUDA_CHECK(cudaStreamCreate(&stream_));

        ncclUniqueId id;
        if (rank_ == 0) {
            std::remove(".nccl_id.bin"); // Remove stale ID from prior run
            ncclGetUniqueId(&id);
            std::ofstream f(".nccl_id.bin", std::ios::binary);
            f.write(reinterpret_cast<const char*>(&id), sizeof(id));
            f.close();
        } else {
            // Rendezvous: wait for rank 0 to write the uniqueId
            for (int retry = 0; retry < 100; ++retry) {
                std::ifstream f(".nccl_id.bin", std::ios::binary);
                if (f.is_open()) {
                    f.read(reinterpret_cast<char*>(&id), sizeof(id));
                    if (f.gcount() == sizeof(id)) break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
        }
        // Initialize NCCL communicator
        ncclResult_t res = ncclCommInitRank(&comm_, world_size_, id, rank_);
        if (res == ncclSuccess) {
            std::cout << "[NCCL] Successfully initialized Rank " << rank_ 
                      << " of " << world_size_ << " on GPU device cuda:" << target_dev << "\n";
        }
    }
#endif

    initialized_ = true;
}

void NCCLCommunicator::finalize() {
    if (!initialized_) return;

#if defined(USE_NCCL) || defined(__CUDACC__)
    if (comm_) {
        ncclCommDestroy(comm_);
        comm_ = nullptr;
    }
    if (stream_) {
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
#endif
    initialized_ = false;
}

void NCCLCommunicator::all_reduce_gradients(Tensor& tensor) {
    if (world_size_ <= 1 || !tensor.grad_ptr<float>()) return;

    size_t count = tensor.numel();

#if defined(USE_NCCL) || defined(__CUDACC__)
    if (tensor.device() == Device::CUDA && comm_) {
        float* d_grad = tensor.grad_ptr<float>();
        // 1. All-Reduce Sum across GPUs
        ncclAllReduce(
            (const void*)d_grad,
            (void*)d_grad,
            count,
            ncclFloat,
            ncclSum,
            comm_,
            stream_
        );
        // 2. Synchronize NCCL stream
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
#endif

    // Scale gradients by 1 / world_size across all devices
    float scale = 1.0f / static_cast<float>(world_size_);
    Tensor grad_v = tensor.grad_view();
    kernels::elementwise_scale(grad_v, scale);
}

void NCCLCommunicator::send_recv_ring(const Tensor& send_tensor, Tensor& recv_tensor, int next_rank, int prev_rank) {
    if (world_size_ <= 1) return;

    size_t count = send_tensor.numel();

#if defined(USE_NCCL) || defined(__CUDACC__)
    if (send_tensor.device() == Device::CUDA && comm_) {
        const float* send_ptr = send_tensor.data_ptr<float>();
        float* recv_ptr = recv_tensor.data_ptr<float>();

        ncclGroupStart();
        ncclSend(send_ptr, count, ncclFloat, next_rank, comm_, stream_);
        ncclRecv(recv_ptr, count, ncclFloat, prev_rank, comm_, stream_);
        ncclGroupEnd();

        CUDA_CHECK(cudaStreamSynchronize(stream_));
        return;
    }
#endif

    // CPU Peer copy fallback
    if (send_tensor.device() == Device::CPU) {
        const float* src = send_tensor.data_ptr<float>();
        float* dst = recv_tensor.data_ptr<float>();
        std::memcpy(dst, src, count * sizeof(float));
    }
}

void NCCLCommunicator::barrier() {
    if (world_size_ <= 1) return;
#if defined(USE_NCCL)
    if (comm_) {
        float dummy = 0.0f;
        ncclAllReduce((const void*)&dummy, (void*)&dummy, 1, ncclFloat, ncclSum, comm_, stream_);
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
#endif
}

} // namespace distributed
} // namespace singularity
