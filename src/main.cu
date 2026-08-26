#include "singularity/config.h"
#include "singularity/nn/model.h"
#include "singularity/optim/adamw.h"
#include "singularity/data/dataloader.h"
#include "singularity/tokenizer/bpe.h"
#include "singularity/inference/sampler.h"
#include "singularity/distributed/nccl_comm.h"

#include <iostream>
#include <chrono>
#include <string>
#include <vector>
#include <iomanip>

using namespace singularity;

void print_banner() {
    std::cout << R"(
  ____  _                   _            _ _            _    ___ 
 / ___|(_)_ __   __ _ _   _| | __ _ _ __(_) |_ _   _   / \  |_ _|
 \___ \| | '_ \ / _` | | | | |/ _` | '__| | __| | | | / _ \  | | 
  ___) | | | | | (_| | |_| | | (_| | |  | | |_| |_| |/ ___ \ | | 
 |____/|_|_| |_|\__, |\__,_|_|\__,_|_|  |_|\__|\__, /_/   \_\___|
                |___/                          |___/             
    Bespoke C++/CUDA 7B Engine | 128k Long-Context FlashAttention
==================================================================
)" << std::endl;
}

void run_train(const std::string& config_type, const std::string& data_path, int max_steps, int batch_size, int seq_len, float lr) {
    // 1. Initialize Distributed NCCL Communicator from Environment (RANK, WORLD_SIZE)
    distributed::NCCLCommunicator::instance().init();
    int rank = distributed::NCCLCommunicator::instance().rank();
    int world_size = distributed::NCCLCommunicator::instance().world_size();

    ModelConfig config;
    if (config_type == "7b" || config_type == "7b_128k") {
        config = ModelConfig::Singularity7B_128k();
    } else {
        config = ModelConfig::Micro125M();
    }

    if (seq_len > 0) config.max_position_embeddings = seq_len;

    if (rank == 0) {
        print_banner();
        config.print_summary();
    }

    Device dev = Device::CPU;
#ifdef __CUDACC__
    int device_count = 0;
    cudaGetDeviceCount(&device_count);
    if (device_count > 0) dev = Device::CUDA;
#endif

    if (rank == 0) {
        std::cout << "[Engine] Initializing 7B Neural Architecture on " 
                  << (dev == Device::CUDA ? "NVIDIA CUDA GPU" : "Host CPU Engine") 
                  << " (Cluster World Size: " << world_size << " GPUs)...\n";
    }

    nn::SingularityModel model(config, dev);
    optim::AdamW optimizer(model.parameters(), lr, 0.9f, 0.95f, 1e-8f, 0.1f);

    int actual_seq_len = (seq_len > 0) ? seq_len : std::min(config.max_position_embeddings, 2048);
    int actual_bs = (batch_size > 0) ? batch_size : config.training.micro_batch_size;

    data::DataLoader dataloader(data_path, actual_bs, actual_seq_len, dev);

    std::cout << "[Training] Starting pre-training loop. Target Steps: " << max_steps << "\n";
    std::cout << "--------------------------------------------------------------------------------\n";
    std::cout << " Step | Loss     | Perplexity | LR       | Step Time | Tokens/Sec | VRAM Alloc\n";
    std::cout << "--------------------------------------------------------------------------------\n";

    for (int step = 1; step <= max_steps; ++step) {
        auto t_start = std::chrono::high_resolution_clock::now();

        // 1. Fetch batch
        data::Batch batch = dataloader.next_batch();

        // 2. Zero gradients
        optimizer.zero_grad();

        // 3. Forward pass + Cross-Entropy Loss
        float loss = model.forward_loss(batch.inputs, batch.targets);

        // 4. Backward pass
        model.backward();

        // 5. Gradient clipping
        optimizer.clip_grad_norm(config.training.grad_clip);

        // 6. Optimizer Step & LR schedule
        optimizer.update_lr_schedule(step, config.training.warmup_steps, config.training.max_steps, config.training.min_learning_rate);
        optimizer.step();

        auto t_end = std::chrono::high_resolution_clock::now();
        double step_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

        int64_t total_tokens_step = actual_bs * actual_seq_len;
        double tokens_per_sec = (total_tokens_step / (step_ms / 1000.0));
        float ppl = std::exp(std::min(loss, 20.0f));

        size_t allocated_mb = MemoryPool::instance().get_allocated_bytes(dev) / (1024 * 1024);

        std::cout << std::setw(5) << step << " | "
                  << std::fixed << std::setprecision(4) << std::setw(8) << loss << " | "
                  << std::fixed << std::setprecision(2) << std::setw(10) << ppl << " | "
                  << std::scientific << std::setprecision(2) << std::setw(8) << optimizer.get_lr() << " | "
                  << std::fixed << std::setprecision(1) << std::setw(7) << step_ms << "ms | "
                  << std::fixed << std::setprecision(0) << std::setw(10) << tokens_per_sec << " | "
                  << std::setw(6) << allocated_mb << " MB\n";

        // Save periodic checkpoint
        if (step % 500 == 0 || step == max_steps) {
            model.save_checkpoint("singularity_checkpoint_step_" + std::to_string(step) + ".bin");
        }
    }

    std::cout << "--------------------------------------------------------------------------------\n";
    std::cout << "[Training] Training iteration run successfully completed.\n";
}

void run_benchmark(int seq_len) {
    print_banner();
    std::cout << "[Benchmark] Profiling 128k Long-Context Tiled FlashAttention...\n";
    std::cout << "Sequence Length: " << seq_len << " tokens\n";
    std::cout << "Query Heads: 32 | KV Heads: 8 (GQA 4:1) | Head Dim: 128\n\n";

    Device dev = Device::CPU;
#ifdef __CUDACC__
    dev = Device::CUDA;
#endif

    Tensor Q({1, seq_len, 32, 128}, DType::FLOAT32, dev);
    Tensor K({1, seq_len, 8, 128}, DType::FLOAT32, dev);
    Tensor V({1, seq_len, 8, 128}, DType::FLOAT32, dev);
    Tensor Out({1, seq_len, 32, 128}, DType::FLOAT32, dev);
    Tensor LSE({1, 32, seq_len}, DType::FLOAT32, dev);

    Q.fill_(0.01f);
    K.fill_(0.01f);
    V.fill_(0.01f);

    // Warmup
    kernels::flash_attention_forward(Q, K, V, Out, LSE, true);

    auto t_start = std::chrono::high_resolution_clock::now();
    int iters = 5;
    for (int i = 0; i < iters; ++i) {
        kernels::flash_attention_forward(Q, K, V, Out, LSE, true);
    }
    auto t_end = std::chrono::high_resolution_clock::now();

    double total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count() / iters;
    
    // TFLOPS formula for causal attention: 2 * (1/2 * S^2) * Hq * D ops = S^2 * Hq * D
    double flops = static_cast<double>(seq_len) * seq_len * 32 * 128;
    double tflops = (flops / (total_ms / 1000.0)) / 1e12;

    std::cout << "Average Latency: " << total_ms << " ms\n";
    std::cout << "Effective Compute Throughput: " << tflops << " TFLOPS\n";
    std::cout << "Memory materialization avoided: " 
              << (static_cast<double>(seq_len) * seq_len * 32 * 4 / (1024.0 * 1024.0 * 1024.0)) 
              << " GB VRAM (saved via SRAM Tiling)\n";
}

void run_generate(const std::string& config_type, const std::string& prompt, const std::string& checkpoint_path) {
    print_banner();
    tokenizer::BPETokenizer tokenizer;
    tokenizer.load("data/vocab.json", "data/merges.txt");
    std::cout << "[Tokenizer] Vocab Size: " << tokenizer.vocab_size() << " tokens.\n";
    std::cout << "[Inference] Prompt: \"" << prompt << "\"\n";

    std::vector<int32_t> tokens = tokenizer.encode(prompt);
    std::cout << "[Inference] Encoded " << tokens.size() << " input tokens.\n";

    ModelConfig config;
    if (config_type == "7b" || config_type == "7b_128k") {
        config = ModelConfig::Singularity7B_128k();
    } else {
        config = ModelConfig::Micro125M();
    }

    Device dev = Device::CPU;
#if defined(USE_CUDA) || defined(__CUDACC__)
    int device_count = 0;
    cudaGetDeviceCount(&device_count);
    if (device_count > 0) dev = Device::CUDA;
#endif

    nn::SingularityModel model(config, dev);
    if (!checkpoint_path.empty()) {
        model.load_checkpoint(checkpoint_path);
    }

    inference::Sampler sampler;

    std::cout << "\n[Generation Output]:\n" << prompt;
    for (int gen = 0; gen < 32; ++gen) {
        Tensor input_ids({1, static_cast<int64_t>(tokens.size())}, DType::INT32, dev);
        if (dev == Device::CUDA) {
            input_ids.copy_from_host(tokens.data(), tokens.size() * sizeof(int32_t));
        } else {
            std::memcpy(input_ids.data_ptr<int32_t>(), tokens.data(), tokens.size() * sizeof(int32_t));
        }

        Tensor logits = model.forward(input_ids);
        Tensor host_logits = logits.to(Device::CPU);
        
        Tensor token_logits({1, config.vocab_size}, DType::FLOAT32, Device::CPU);
        const float* all_logits = host_logits.data_ptr<float>();
        float* t_logits = token_logits.data_ptr<float>();
        std::memcpy(t_logits, all_logits + (tokens.size() - 1) * config.vocab_size, config.vocab_size * sizeof(float));

        int32_t next_token = sampler.sample(token_logits);
        tokens.push_back(next_token);
        std::cout << tokenizer.decode({next_token}) << std::flush;
    }
    std::cout << "\n\n[Inference Completed]\n";
}

int main(int argc, char** argv) {
    std::string mode = "train";
    std::string config_name = "micro";
    std::string data_path = "data/train.bin";
    int steps = 10;
    int batch_size = 2;
    int seq_len = 512;
    float lr = 3e-4f;
    std::string prompt = "Artificial intelligence at the singularity";
    std::string checkpoint_path = "";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "train" || arg == "benchmark" || arg == "generate") mode = arg;
        else if (arg == "--config" && i + 1 < argc) config_name = argv[++i];
        else if (arg == "--data" && i + 1 < argc) data_path = argv[++i];
        else if (arg == "--steps" && i + 1 < argc) steps = std::stoi(argv[++i]);
        else if (arg == "--batch_size" && i + 1 < argc) batch_size = std::stoi(argv[++i]);
        else if (arg == "--seq_len" && i + 1 < argc) seq_len = std::stoi(argv[++i]);
        else if (arg == "--lr" && i + 1 < argc) lr = std::stof(argv[++i]);
        else if (arg == "--prompt" && i + 1 < argc) prompt = argv[++i];
        else if (arg == "--weights" && i + 1 < argc) checkpoint_path = argv[++i];
    }

    if (mode == "train") {
        run_train(config_name, data_path, steps, batch_size, seq_len, lr);
    } else if (mode == "benchmark") {
        run_benchmark(seq_len > 0 ? seq_len : 131072);
    } else if (mode == "generate") {
        run_generate(config_name, prompt, checkpoint_path);
    }

    return 0;
}
