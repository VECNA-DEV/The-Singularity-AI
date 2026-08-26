#include "singularity/kernels/gemm.cuh"
#include <stdexcept>

namespace singularity {
namespace kernels {

#ifdef __CUDACC__
static cublasHandle_t get_cublas_handle() {
    static thread_local cublasHandle_t handle = nullptr;
    if (!handle) {
        CUBLAS_CHECK(cublasCreate(&handle));
    }
    return handle;
}

// Custom 2D Tiled CUDA Matrix Multiplication kernel
template <int BLOCK_SIZE = 16>
__global__ void tiled_gemm_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K,
    float alpha, float beta
) {
    __shared__ float sA[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ float sB[BLOCK_SIZE][BLOCK_SIZE];

    int row = blockIdx.y * BLOCK_SIZE + threadIdx.y;
    int col = blockIdx.x * BLOCK_SIZE + threadIdx.x;

    float acc = 0.0f;

    int num_tiles = (K + BLOCK_SIZE - 1) / BLOCK_SIZE;
    for (int t = 0; t < num_tiles; ++t) {
        int tiled_col = t * BLOCK_SIZE + threadIdx.x;
        int tiled_row = t * BLOCK_SIZE + threadIdx.y;

        if (row < M && tiled_col < K) {
            sA[threadIdx.y][threadIdx.x] = A[row * K + tiled_col];
        } else {
            sA[threadIdx.y][threadIdx.x] = 0.0f;
        }

        if (tiled_row < K && col < N) {
            sB[threadIdx.y][threadIdx.x] = B[tiled_row * N + col];
        } else {
            sB[threadIdx.y][threadIdx.x] = 0.0f;
        }

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BLOCK_SIZE; ++k) {
            acc += sA[threadIdx.y][k] * sB[k][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < M && col < N) {
        int idx = row * N + col;
        if (beta == 0.0f) {
            C[idx] = alpha * acc;
        } else {
            C[idx] = alpha * acc + beta * C[idx];
        }
    }
}
#endif

void gemm_forward(
    const Tensor& A,
    const Tensor& B,
    Tensor& C,
    bool transA,
    bool transB,
    float alpha,
    float beta
) {
    int64_t M = transA ? A.size(1) : A.size(0);
    int64_t K = transA ? A.size(0) : A.size(1);
    int64_t N = transB ? B.size(0) : B.size(1);

    if (C.device() == Device::CUDA) {
#ifdef __CUDACC__
        cublasHandle_t handle = get_cublas_handle();

        // cuBLAS is column-major. To compute C = A * B in row-major:
        // C^T = B^T * A^T
        cublasOperation_t opA = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
        cublasOperation_t opB = transA ? CUBLAS_OP_T : CUBLAS_OP_N;

        int lda = transB ? K : N;
        int ldb = transA ? M : K;
        int ldc = N;

        const float* d_A = A.data_ptr<float>();
        const float* d_B = B.data_ptr<float>();
        float* d_C = C.data_ptr<float>();

        CUBLAS_CHECK(cublasSgemm(
            handle,
            opA, opB,
            (int)N, (int)M, (int)K,
            &alpha,
            d_B, lda,
            d_A, ldb,
            &beta,
            d_C, ldc
        ));
#endif
    } else {
        // CPU Reference Fallback with OpenMP
        const float* a_ptr = A.data_ptr<float>();
        const float* b_ptr = B.data_ptr<float>();
        float* c_ptr = C.data_ptr<float>();

        #pragma omp parallel for collapse(2)
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < N; ++j) {
                float sum = 0.0f;
                for (int64_t k = 0; k < K; ++k) {
                    float a_val = transA ? a_ptr[k * M + i] : a_ptr[i * K + k];
                    float b_val = transB ? b_ptr[j * K + k] : b_ptr[k * N + j];
                    sum += a_val * b_val;
                }
                if (beta == 0.0f) {
                    c_ptr[i * N + j] = alpha * sum;
                } else {
                    c_ptr[i * N + j] = alpha * sum + beta * c_ptr[i * N + j];
                }
            }
        }
    }
}

void linear_backward(
    const Tensor& X,
    const Tensor& W,
    const Tensor& dY,
    Tensor& dX,
    Tensor& dW
) {
    // dX = dY @ W (where W is [out_features, in_features]) -> dX = dY [M, N] @ W [N, K]
    // dW = dY^T @ X -> dW [N, K] = dY^T [N, M] @ X [M, K]
    gemm_forward(dY, W, dX, false, false, 1.0f, 0.0f);
    gemm_forward(dY, X, dW, true, false, 1.0f, 1.0f); // Accumulate gradient into dW
}

} // namespace kernels
} // namespace singularity
