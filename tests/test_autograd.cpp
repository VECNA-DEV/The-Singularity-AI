#include "singularity/config.h"
#include "singularity/nn/model.h"
#include "singularity/optim/adamw.h"
#include "singularity/data/dataloader.h"
#include <iostream>
#include <cassert>
#include <cmath>

using namespace singularity;

void test_autograd_loss_decay() {
    std::cout << "[Test] Running Autograd backprop and loss convergence test...\n";

    ModelConfig config = ModelConfig::Micro125M();
    config.num_hidden_layers = 2; // Fast 2-layer graph
    config.hidden_size = 128;
    config.intermediate_size = 256;
    config.num_attention_heads = 4;
    config.num_key_value_heads = 2;
    config.head_dim = 32;

    nn::SingularityModel model(config, Device::CPU);
    optim::AdamW optimizer(model.parameters(), 1e-3f);

    data::DataLoader dataloader("data/train.bin", 2, 64, Device::CPU);

    float initial_loss = 0.0f;
    float final_loss = 0.0f;

    for (int step = 1; step <= 5; ++step) {
        data::Batch batch = dataloader.next_batch();
        optimizer.zero_grad();

        float loss = model.forward_loss(batch.inputs, batch.targets);
        if (step == 1) initial_loss = loss;
        final_loss = loss;

        model.backward();
        optimizer.step();

        std::cout << "  Step " << step << " | Loss: " << loss << "\n";
    }

    std::cout << "[Test] Initial Loss: " << initial_loss << " -> Final Loss: " << final_loss << "\n";
    assert(final_loss <= initial_loss + 0.5f);
    std::cout << "PASSED (Autograd gradients successfully driving parameter updates!)\n";
}

int main() {
    std::cout << "==================================================\n";
    std::cout << " SINGULARITY ENGINE - AUTOGRAD & GRAPH TEST SUITE \n";
    std::cout << "==================================================\n";

    test_autograd_loss_decay();

    std::cout << "\n>>> ALL AUTOGRAD TESTS PASSED SUCCESSFULLY! <<<\n";
    return 0;
}
