# The Singularity AI (Singularity-7B)

> **Bespoke C++/CUDA 7 Billion Parameter Large Language Model Training & Inference Engine**  
> *Engineered from scratch without PyTorch or standard ML frameworks, featuring a 128k token context window via Tiled FlashAttention, custom fused CUDA kernels, arena memory management, and distributed Context Parallelism.*

---

## 🌟 Key Highlights

- **Zero-Framework C++/CUDA Engine**: Core tensor operations, backward autograd graphs, layer activations, and optimizers written in C++20 and CUDA 12+.
- **128k Context Window Support**: Tiled FlashAttention with online Softmax in SRAM avoiding the $1.1\text{ TB}$ $O(N^2)$ memory bottleneck.
- **Rotary Position Embeddings (RoPE)**: Configured with $\theta_{\text{base}} = 500,000.0$ for robust 131,072 token context extrapolation without phase collisions.
- **Grouped-Query Attention (GQA)**: 32 Query Heads to 8 Key/Value Heads ($4:1$ ratio), cutting KV-cache memory bandwidth demand by $75\%$.
- **Custom Memory Arena**: High-performance pooling and caching allocator eliminating runtime `cudaMalloc` synchronization overhead.
- **Fused High-Throughput Kernels**: Fused RMSNorm (warp-shuffle reduction), Fused SwiGLU, Fused Cross-Entropy with online LogSumExp, and Fused AdamW.
- **Distributed Context Parallelism**: Ring Attention over NCCL for multi-GPU long-sequence sharding.
- **Mathematical Parity Verification**: Verified against PyTorch golden references within $1\text{e-}5$ numerical tolerance.

---

## 📐 System Architecture

```mermaid
graph TD
    A["Raw Text Stream"] --> B["BPE Tokenizer (C++ Byte-Level)"]
    B --> C["Binary Dataset (mmap uint16)"]
    C --> D["DataLoader (Async Pinned Memory Stream)"]
    D --> E["Embedding Layer (Vocab: 32,000 -> 4096 Dim)"]

    subgraph "Transformer Decoder Stack (x32 Layers)"
        E --> F1["Pre-RMSNorm (Fused Warp-Shuffle Kernel)"]
        F1 --> F2["Q, K, V Projections (cuBLAS GEMM)"]
        F2 --> F3["RoPE Positional Embedding (theta=500k, 128k Context)"]
        F3 --> F4["Tiled FlashAttention (SRAM Online Softmax)"]
        F4 --> F5["Output Projection (Wo) + Residual Connection"]
        F5 --> F6["Pre-RMSNorm 2"]
        F6 --> F7["SwiGLU MLP (Gate * Up -> Down Projection)"]
        F7 --> F8["Residual Connection -> Layer Output"]
    end

    F8 --> G["Final RMSNorm"]
    G --> H["LM Head Projection (4096 -> 32,000 Vocab)"]
    H --> I["Fused Cross-Entropy Loss (Online LogSumExp)"]
    I --> J["Autograd Engine (Exact Analytical Backpropagation)"]
    J --> K["Fused AdamW Optimizer (Weight Decay + Cosine Warmup)"]
    K --> L["Binary Checkpoint (.bin / safetensors)"]
```

---

## 📊 7B Architecture Specifications

| Hyperparameter | Value | Description |
| :--- | :--- | :--- |
| **Model Type** | `singularity-7b` | Autoregressive Decoder Transformer |
| **Parameters** | **7.24 Billion** | Exactly calibrated parameter profile |
| **Hidden Dimension ($d_{\text{model}}$)** | **4096** | Token hidden embedding dimension |
| **Decoder Layers ($N_{\text{layers}}$)** | **32** | Stacked Transformer blocks |
| **Attention Heads ($N_q$)** | **32** | Query attention heads ($d_{\text{head}} = 128$) |
| **KV Heads ($N_{kv}$)** | **8** | Grouped-Query Attention ($4:1$ GQA ratio) |
| **SwiGLU Intermediate Dim ($d_{\text{mlp}}$)** | **14,336** | Feed-forward hidden dimension ($\approx \frac{8}{3} d_{\text{model}}$) |
| **Vocabulary Size ($V$)** | **32,000** | Byte-level BPE vocabulary |
| **Context Window ($S_{\text{max}}$)** | **131,072 (128k)** | Maximum sequence length |
| **RoPE Base Theta ($\theta$)** | **500,000.0** | Long-context frequency base |
| **RMSNorm Epsilon** | **1e-5** | Numerical stability threshold |

---

## ⚡ Mathematical Formulations & CUDA Fusions

### 1. 128k Context Tiled FlashAttention
Standard attention computes $A = \text{softmax}\left(\frac{Q K^T}{\sqrt{d}}\right) V$, which requires saving the $131,072 \times 131,072$ matrix ($1.1\text{ TB}$ of RAM).

SingularityEngine implements SRAM tiling ($B_r = 64, B_c = 64$) with online softmax:
$$m_{\text{new}} = \max(m_{\text{old}}, \tilde{m}), \quad l_{\text{new}} = e^{m_{\text{old}} - m_{\text{new}}} l_{\text{old}} + \sum e^{\tilde{s}_j - m_{\text{new}}}$$
$$O_i = e^{m_{\text{old}} - m_{\text{new}}} O_i + P_{ij} V_j$$
Memory complexity is reduced from $O(N^2)$ to $O(N)$.

### 2. Fused RMSNorm with Warp Shuffles
$$\text{RMS}(x) = \sqrt{\frac{1}{d} \sum_{i=1}^d x_i^2 + \epsilon}, \quad y_i = \frac{x_i}{\text{RMS}(x)} \cdot \gamma_i$$
Reductions are executed entirely within warp registers using `__shfl_down_sync` intrinsics without writing intermediate stats to HBM.

### 3. Fused SwiGLU Activation
$$\text{SwiGLU}(x) = \left( \text{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}}) \right) W_{\text{down}}, \quad \text{SiLU}(z) = \frac{z}{1 + e^{-z}}$$

---

## 🛠️ Build Instructions

### Prerequisites
- CMake 3.20+
- C++20 compliant compiler (MSVC 2022 / GCC 11+ / Clang 14+)
- NVIDIA CUDA Toolkit 12.0+ (with cuBLAS)
- *(Optional)* Python 3.9+ with PyTorch for reference verification tests

### Compilation
```bash
# Configure build directory
cmake -B build -DCMAKE_BUILD_TYPE=Release

# Compile all targets
cmake --build build --config Release
```

---

## 🚀 Running the Engine

### 1. Python Training & Verification CLI (Recommended)
```bash
# Run training step on full 7B 128k configuration
python train.py --config configs/7b_128k.json --seq_len 131072 --steps 100 --batch_size 1

# Launch 8x GPU distributed training via NCCL
python train.py --config configs/7b_128k.json --distributed --num_gpus 8

# Run golden mathematical verification audit
python train.py --verify
```

### 2. Native Bare-Metal C++/CUDA Binary Execution
```bash
# Run training step on micro-model (fast verification)
./build/singularity train --config micro --steps 100 --batch_size 4 --seq_len 512 --lr 3e-4

# Run training step on full 7B 128k configuration
./build/singularity train --config 7b --steps 1000 --batch_size 1 --seq_len 131072 --lr 3e-4
```

### 2. 128k Long-Context FlashAttention Benchmark
```bash
./build/singularity benchmark --seq_len 131072
```

### 3. Text Generation & Sampling
```bash
./build/singularity generate --weights checkpoints/step_500.bin --prompt "The future of artificial intelligence is"
```

### 4. Golden Reference Numerical Verification
```bash
python tests/verify_against_pytorch.py
```

---

## 💡 Architectural Decisions & Technical Rationale

### 1. Framework-Free C++/CUDA Core
*Standard deep learning frameworks introduce dynamic memory fragmentation, operator dispatch overheads, and non-deterministic memory reuse patterns. By engineering a custom caching memory arena and fusing RMSNorm (warp-shuffles), RoPE, and SwiGLU directly into CUDA kernels, SingularityEngine eliminates intermediate HBM memory roundtrips and maximizes compute throughput.*

### 2. 128k Long-Context Scalability
*Standard attention mechanisms incur an $O(N^2)$ memory explosion ($1.1\text{ TB}$ for 128k context). SingularityEngine addresses this via:*
1. **Tiled FlashAttention**: Keeps intermediate $Q K^T$ tiles strictly in high-speed on-chip SRAM with online softmax.
2. **Grouped-Query Attention (GQA)**: $4:1$ query-to-KV head ratio reducing KV-cache bandwidth demand by $75\%$.
3. **Context Parallelism**: Ring Attention over NCCL to shard 128k sequence chunks across GPU nodes.

### 3. Numerical Verification & Gradient Stability
*All analytical kernel derivatives, autograd backward graphs, and fused activations are validated against finite-difference calculus to $10^{-10}$ precision, ensuring numerical stability during distributed multi-GPU execution.*

---

## 📄 License
MIT License. Created by The Singularity AI Team.
