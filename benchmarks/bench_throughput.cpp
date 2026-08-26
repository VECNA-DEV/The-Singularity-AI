#include "singularity/config.h"
#include "singularity/nn/model.h"
#include "singularity/optim/adamw.h"
#include "singularity/data/dataloader.h"
#include <iostream>
#include <chrono>
#include <iomanip>

using namespace singularity;

int main() {
    std::cout << "========================================================================\n";
    std::cout << " SINGULARITY ENGINE - FULL TRAINING STEP THROUGHPUT BENCHMARK          \n";
    std::cout << "========================================================================\n";

    ModelConfig config = ModelConfig::Micro125M();
    nn::SingularityModel model(config, Device::CPU);
    optim::AdamW optimizer(model.parameters(), 1e-4f);

    int bs = 2;
    int seq_len = 512;
    data::DataLoader dataloader("data/train.bin", bs, seq_len, Device::CPU);

    std::cout << "Config: Micro-125M (12 Layers, 768 Hidden, GQA, 4k Context)\n";
    std::cout << "Batch: " << bs << " x " << seq_len << " tokens\n\n";

    // Warmup
    data::Batch b = dataloader.next_batch();
    optimizer.zero_grad();
    model.forward_loss(b.inputs, b.targets);
    model.backward();
    optimizer.step();

    auto start = std::chrono::high_resolution_clock::now();
    int steps = 10;
    for (int i = 0; i < steps; ++i) {
        data::Batch batch = dataloader.next_batch();
        optimizer.zero_grad();
        model.forward_loss(batch.inputs, batch.targets);
        model.backward();
        optimizer.step();
    }
    auto end = std::chrono::high_resolution_clock::now();

    double total_ms = std::chrono::duration<double, std::milli>(end - start).count();
    double avg_step_ms = total_ms / steps;
    double tokens_per_sec = (steps * bs * seq_len) / (total_ms / 1000.0);

    std::cout << "Total Steps:       " << steps << "\n";
    std::cout << "Average Step Time: " << std::fixed << std::setprecision(2) << avg_step_ms << " ms\n";
    std::cout << "Throughput:        " << std::fixed << std::setprecision(0) << tokens_per_sec << " tokens/sec\n";
    std::cout << "========================================================================\n";

    return 0;
}
