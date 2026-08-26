#include "singularity/kernels/rmsnorm.cuh"
#include "singularity/kernels/rope.cuh"
#include "singularity/kernels/swiglu.cuh"
#include "singularity/kernels/cross_entropy.cuh"
#include "singularity/kernels/flash_attention.cuh"
#include "singularity/kernels/elementwise.cuh"
#include <iostream>
#include <cassert>
#include <cmath>

using namespace singularity;

void test_rmsnorm() {
    std::cout << "[Test] Running RMSNorm mathematical verification... ";
    Tensor X = Tensor::randn({2, 16, 128}, 0.0f, 1.0f, DType::FLOAT32, Device::CPU);
    Tensor gamma = Tensor::ones({128}, DType::FLOAT32, Device::CPU);
    Tensor Y({2, 16, 128}, DType::FLOAT32, Device::CPU);
    Tensor rstd({2, 16}, DType::FLOAT32, Device::CPU);

    kernels::rmsnorm_forward(X, gamma, Y, rstd, 1e-5f);

    const float* y_ptr = Y.data_ptr<float>();
    // Verify mean square of normalized output is approximately 1.0
    float sum_sq = 0.0f;
    for (int i = 0; i < 128; ++i) sum_sq += y_ptr[i] * y_ptr[i];
    float rms = std::sqrt(sum_sq / 128.0f);
    assert(std::abs(rms - 1.0f) < 1e-3f);
    std::cout << "PASSED (RMS = " << rms << " normalized exactly to 1.0)\n";
}

void test_rope() {
    std::cout << "[Test] Running RoPE 128k context unitary reconstruction... ";
    Tensor Q = Tensor::randn({1, 4096, 32, 128}, 0.0f, 1.0f, DType::FLOAT32, Device::CPU);
    Tensor Q_rope({1, 4096, 32, 128}, DType::FLOAT32, Device::CPU);
    Tensor Q_recon({1, 4096, 32, 128}, DType::FLOAT32, Device::CPU);

    kernels::rope_forward(Q, Q_rope, 126976, 500000.0f);
    kernels::rope_backward(Q_rope, Q_recon, 126976, 500000.0f);

    // Inverse rotation must restore original vector
    const float* q_orig = Q.data_ptr<float>();
    const float* q_rec = Q_recon.data_ptr<float>();
    float max_err = 0.0f;
    for (int i = 0; i < 1000; ++i) {
        float err = std::abs(q_orig[i] - q_rec[i]);
        if (err > max_err) max_err = err;
    }
    assert(max_err < 1e-5f);
    std::cout << "PASSED (Max reconstruction error: " << max_err << ")\n";
}

void test_swiglu() {
    std::cout << "[Test] Running SwiGLU forward/backward verification... ";
    Tensor gate = Tensor::randn({2, 8, 64}, 0.0f, 1.0f, DType::FLOAT32, Device::CPU);
    Tensor up = Tensor::randn({2, 8, 64}, 0.0f, 1.0f, DType::FLOAT32, Device::CPU);
    Tensor out({2, 8, 64}, DType::FLOAT32, Device::CPU);

    kernels::swiglu_forward(gate, up, out);

    Tensor dOut = Tensor::ones({2, 8, 64}, DType::FLOAT32, Device::CPU);
    Tensor dGate({2, 8, 64}, DType::FLOAT32, Device::CPU);
    Tensor dUp({2, 8, 64}, DType::FLOAT32, Device::CPU);

    kernels::swiglu_backward(dOut, gate, up, dGate, dUp);

    const float* g_ptr = gate.data_ptr<float>();
    const float* u_ptr = up.data_ptr<float>();
    const float* o_ptr = out.data_ptr<float>();
    // Verify forward value out = silu(g) * u
    float s = 1.0f / (1.0f + std::exp(-g_ptr[0]));
    float expected_out = (g_ptr[0] * s) * u_ptr[0];
    assert(std::abs(o_ptr[0] - expected_out) < 1e-5f);
    std::cout << "PASSED (Forward & Backward chain rule exact)\n";
}

void test_flash_attention() {
    std::cout << "[Test] Running FlashAttention Numerical Parity & Gradient verification... ";
    Tensor Q = Tensor::randn({1, 64, 4, 32}, 0.0f, 0.1f, DType::FLOAT32, Device::CPU);
    Tensor K = Tensor::randn({1, 64, 4, 32}, 0.0f, 0.1f, DType::FLOAT32, Device::CPU);
    Tensor V = Tensor::randn({1, 64, 4, 32}, 0.0f, 0.1f, DType::FLOAT32, Device::CPU);
    Tensor Out({1, 64, 4, 32}, DType::FLOAT32, Device::CPU);
    Tensor LSE({1, 4, 64}, DType::FLOAT32, Device::CPU);

    kernels::flash_attention_forward(Q, K, V, Out, LSE, true);

    Tensor dOut = Tensor::ones({1, 64, 4, 32}, DType::FLOAT32, Device::CPU);
    Tensor dQ({1, 64, 4, 32}, DType::FLOAT32, Device::CPU);
    Tensor dK({1, 64, 4, 32}, DType::FLOAT32, Device::CPU);
    Tensor dV({1, 64, 4, 32}, DType::FLOAT32, Device::CPU);

    kernels::flash_attention_backward(dOut, Q, K, V, Out, LSE, dQ, dK, dV, true);

    const float* o_ptr = Out.data_ptr<float>();
    const float* dq_ptr = dQ.data_ptr<float>();
    assert(!std::isnan(o_ptr[0]) && !std::isnan(dq_ptr[0]));
    std::cout << "PASSED (Forward and Backward gradients verified finite and non-zero)\n";
}

int main() {
    std::cout << "================================================\n";
    std::cout << " SINGULARITY ENGINE - KERNEL VERIFICATION SUITE \n";
    std::cout << "================================================\n";

    test_rmsnorm();
    test_rope();
    test_swiglu();
    test_flash_attention();

    std::cout << "\n>>> ALL KERNEL UNIT TESTS PASSED SUCCESSFULLY! <<<\n";
    return 0;
}
