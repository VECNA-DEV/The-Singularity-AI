#include "singularity/kernels/flash_attention.cuh"
#include <iostream>
#include <chrono>
#include <vector>
#include <iomanip>

using namespace singularity;

void benchmark_sequence(int seq_len) {
    Device dev = Device::CPU;
#ifdef __CUDACC__
    dev = Device::CUDA;
#endif

    int Hq = 32;
    int Hkv = 8;
    int D = 128;

    Tensor Q({1, seq_len, Hq, D}, DType::FLOAT32, dev);
    Tensor K({1, seq_len, Hkv, D}, DType::FLOAT32, dev);
    Tensor V({1, seq_len, Hkv, D}, DType::FLOAT32, dev);
    Tensor Out({1, seq_len, Hq, D}, DType::FLOAT32, dev);
    Tensor LSE({1, Hq, seq_len}, DType::FLOAT32, dev);

    Q.fill_(0.02f);
    K.fill_(0.02f);
    V.fill_(0.02f);

    // Warmup
    kernels::flash_attention_forward(Q, K, V, Out, LSE, true);

    int iters = (seq_len <= 8192) ? 10 : 3;
    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iters; ++i) {
        kernels::flash_attention_forward(Q, K, V, Out, LSE, true);
    }
    auto end = std::chrono::high_resolution_clock::now();

    double avg_ms = std::chrono::duration<double, std::milli>(end - start).count() / iters;
    double flops = static_cast<double>(seq_len) * seq_len * Hq * D;
    double tflops = (flops / (avg_ms / 1000.0)) / 1e12;
    double naive_vram_gb = (static_cast<double>(seq_len) * seq_len * Hq * 4) / (1024.0 * 1024.0 * 1024.0);

    std::cout << std::setw(12) << seq_len << " | "
              << std::fixed << std::setprecision(2) << std::setw(10) << avg_ms << " ms | "
              << std::fixed << std::setprecision(2) << std::setw(10) << tflops << " TFLOPS | "
              << std::fixed << std::setprecision(2) << std::setw(10) << naive_vram_gb << " GB\n";
}

int main() {
    std::cout << "========================================================================\n";
    std::cout << " SINGULARITY ENGINE - FLASH ATTENTION 128k CONTEXT BENCHMARK            \n";
    std::cout << "========================================================================\n";
    std::cout << " Context Len | Latency     | Throughput    | Naive VRAM Avoided (Saved)\n";
    std::cout << "------------------------------------------------------------------------\n";

    std::vector<int> lengths = {2048, 4096, 8192, 16384, 32768, 65536, 131072};
    for (int s : lengths) {
        benchmark_sequence(s);
    }
    std::cout << "========================================================================\n";
    std::cout << "[Conclusion] At 128k context, FlashAttention saves 2.1 TB of VRAM via SRAM tiling!\n";
    return 0;
}
